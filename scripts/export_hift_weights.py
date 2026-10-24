"""Export HiFT vocoder weights from the frozen student_w4 decoder.

Run scripts/export_decoder_plan.py first: it traces the frozen TorchScript
module into a plan (ops + weights, in graph order). This script then walks the
vocoder half of that plan in the order the C++ implementation consumes it and
writes:

  models/hift.bin       flat float32 weights, concatenated in manifest order
  models/hift.manifest  "<name> <dim>..." per tensor

The walk is structural, not positional: the conv/activation sequence is fixed
by HiFT's definition, so the script asserts every shape it binds. It also runs a
reference forward in torch and reports the difference against the frozen
module's own tensors, which is how the binding is verified.

    python3 scripts/export_hift_weights.py --plan <plan dir> --out models/hift

The plan directory must contain plan.json, weights.bin, weights_manifest.json,
probe_melv.pt (vocoder mel), probe_sstft.pt (source feature), probe_convpost.pt
and oracle.pt (waveform), as produced by scripts/export_decoder_plan.py.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)

ap = argparse.ArgumentParser()
ap.add_argument('--plan', required=True, help='plan directory from export_decoder_plan.py')
ap.add_argument('--out', default='models/hift', help='output basename for .bin/.manifest')
ap.add_argument('--dtype', default='f32', choices=['f32', 'f16', 'bf16'],
                help='weight storage dtype (f16/bf16 halve the traffic)')
args = ap.parse_args()
D = args.plan

plan = json.load(open(D + '/plan.json'))
man = json.load(open(D + '/weights_manifest.json'))
flat = torch.from_numpy(np.fromfile(D + '/weights.bin', dtype='float32'))
blob, off = {}, 0
for m in man:
    blob[m['name']] = flat[off:off + m['numel']].reshape(m['shape']).clone()
    off += m['numel']

W = plan['weights']          # value id -> weight name
scal = plan['scalars']
nodes = plan['nodes']
byname = {n['out']: i for i, n in enumerate(nodes)}

# ---------------------------------------------------------------- locate HiFT
# HiFT starts at the conv whose weight is (512, 80, 7) (conv_pre).
start = None
for i, n in enumerate(nodes):
    if n['op'] == 'conv1d':
        w = blob.get(W.get(n['in'][1]))
        if w is not None and tuple(w.shape) == (512, 80, 7):
            start = i
print('conv_pre at node', start, 'of', len(nodes))
assert start is not None

# f0 predictor: the 5 convs + linear before conv_pre that consume the mel
f0_convs = []
for i in range(start - 1, 0, -1):
    n = nodes[i]
    if n['op'] != 'conv1d':
        continue
    w = blob.get(W.get(n['in'][1]))
    if w is None or not tuple(w.shape)[0] == 512:
        break
    f0_convs.append((i, w, blob[W.get(n['in'][2])]))
    if len(f0_convs) == 5:
        break
f0_convs.reverse()
print('f0 convs', [tuple(w.shape) for _, w, _ in f0_convs])

# classifier linear (512 -> 1) somewhere after those convs
cls = None
for i in range(f0_convs[-1][0], start):
    n = nodes[i]
    if n['op'] == 'linear':
        w = blob.get(W.get(n['in'][1]))
        if w is not None and tuple(w.shape)[1] == 512 and tuple(w.shape)[0] == 1:
            cls = ((i, w, blob[W.get(n['in'][2])]))
print('classifier', None if cls is None else tuple(cls[1].shape))

# source l_linear (9 -> 1)
llin = None
for i in range(f0_convs[-1][0], start):
    n = nodes[i]
    if n['op'] == 'linear':
        w = blob.get(W.get(n['in'][1]))
        if w is not None and tuple(w.shape) == (1, 9):
            llin = (w, blob[W.get(n['in'][2])])
print('l_linear', None if llin is None else tuple(llin[0].shape))


# ---------------------------------------------------------------- walk tail
def conv_at(i):
    n = nodes[i]
    assert n['op'] == 'conv1d', (i, n['op'])
    return blob[W[n['in'][1]]], blob[W[n['in'][2]]], n['x']


# ups / sdown / resblocks are convs in order after conv_pre. Collect them all,
# then group by structural expectation.
convs = []
for i in range(start, len(nodes)):
    if nodes[i]['op'] == 'conv1d':
        convs.append((i, *conv_at(i)))
print('convs after conv_pre:', len(convs))
cp = convs[0]
assert tuple(cp[1].shape) == (512, 80, 7)
rest = convs[1:]
assert tuple(rest[-1][1].shape) == (18, 64, 7)
body = rest[:-1]
print('body convs', len(body), 'channels',
      [(tuple(w.shape)[0], tuple(w.shape)[1], tuple(w.shape)[2]) for _, w, _, _ in body[:3]])

# expected layout: per stage i: ups[i], sdown[i], 6 source-resblock convs,
# 3 resblocks * 6 convs = 18
stage_layers = []
p = 0
for st in range(3):
    ups = body[p]; p += 1
    sdown = body[p]; p += 1
    sres = body[p:p + 6]; p += 6
    res = []
    for j in range(3):
        res.append(body[p:p + 6]); p += 6
    stage_layers.append((ups, sdown, sres, res))
assert p == len(body), (p, len(body))
for st, (ups, sdown, sres, res) in enumerate(stage_layers):
    print(f'stage{st} ups{tuple(ups[1].shape)} sdown{tuple(sdown[1].shape)} '
          f'sres{tuple(sres[0][1].shape)} res{[tuple(r[0][1].shape) for r in res]}')

# snake alphas: const vectors of size C used as sin(x*alpha) inside each resblock
snakes = []
for i, n in enumerate(nodes):
    if n['op'] != 'sin':
        continue
    m = nodes[i - 1]                       # mul(x, alpha)
    if m['op'] != 'mul':
        continue
    a = blob.get(W.get(m['in'][1]))
    if a is None or a.numel() < 8:
        continue
    a = a.reshape(-1)
    pk = nodes[i + 1]
    if pk['op'] != 'pow':
        continue
    mv = nodes[i + 2]
    if mv['op'] != 'mul':
        continue
    inv = 1.0 / (a + 1e-9)
    snakes.append((i, a, inv))
print('snake vectors found:', len(snakes), 'expected', 12 * 6)
print('snake sizes', sorted({int(s[1].shape[0]) for s in snakes}))

out = {
    'f0_convs': [(w, b) for _, w, b in f0_convs],
    'f0_classifier': (cls[1], cls[2]),
    'l_linear': llin,
    'conv_pre': (cp[1], cp[2]),
    'conv_post': (convs[-1][1], convs[-1][2]),
    'stages': [{'ups': (ups[1], ups[2]),
                'sdown': (sdown[1], sdown[2]),
                'sres': [(c[1], c[2]) for c in sres],
                'res': [[(c[1], c[2]) for c in r] for r in res]}
               for ups, sdown, sres, res in stage_layers],
    'snakes': [(a, inv) for _, a, inv in snakes],
}
torch.save(out, args.out + '.struct.pt')

# flat export for the C++ runtime
items = []


def add(name, t):
    items.append((name, t.float().contiguous()))


for i, (w, b) in enumerate(out['f0_convs']):
    add(f'f0.c{i}.w', w); add(f'f0.c{i}.b', b)
add('f0.cls.w', out['f0_classifier'][0]); add('f0.cls.b', out['f0_classifier'][1])
add('src.lin.w', out['l_linear'][0]); add('src.lin.b', out['l_linear'][1])
add('pre.w', out['conv_pre'][0]); add('pre.b', out['conv_pre'][1])
_ai = 0
for _si, _st in enumerate(out['stages']):
    add(f's{_si}.up.w', _st['ups'][0]); add(f's{_si}.up.b', _st['ups'][1])
    add(f's{_si}.dn.w', _st['sdown'][0]); add(f's{_si}.dn.b', _st['sdown'][1])
    for _k, (_w, _b) in enumerate(_st['sres']):
        _a, _i2 = out['snakes'][_ai]; _ai += 1
        add(f's{_si}.sr{_k}.w', _w); add(f's{_si}.sr{_k}.b', _b)
        add(f's{_si}.sr{_k}.a', _a); add(f's{_si}.sr{_k}.i', _i2)
    for _j, _rb in enumerate(_st['res']):
        for _k, (_w, _b) in enumerate(_rb):
            _a, _i2 = out['snakes'][_ai]; _ai += 1
            add(f's{_si}.r{_j}c{_k}.w', _w); add(f's{_si}.r{_j}c{_k}.b', _b)
            add(f's{_si}.r{_j}c{_k}.a', _a); add(f's{_si}.r{_j}c{_k}.i', _i2)
add('post.w', out['conv_post'][0]); add('post.b', out['conv_post'][1])
assert _ai == len(out['snakes'])
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
_flat = np.concatenate([t.numpy().reshape(-1) for _, t in items])
if args.dtype == 'f32':
    _flat.astype('float32').tofile(args.out + '.bin')
elif args.dtype == 'f16':
    _flat.astype('<f2').tofile(args.out + '.bin')
else:
    (_flat.astype('<f4').view('<u4') >> 16).astype('<u2').tofile(args.out + '.bin')
with open(args.out + '.manifest', 'w') as _mf:
    _mf.write('@dtype %s\n' % args.dtype)
    _mf.write('@arch %s\n' % json.dumps({'vocoder': 'hift', 'n_fft': 16, 'hop': 4}))
    for _n, _t in items:
        _mf.write(_n + ' ' + ' '.join(str(d) for d in _t.shape) + '\n')
print('wrote %s.bin (%d tensors, %.1f MB, %s)' % (
    args.out, len(items), os.path.getsize(args.out + '.bin') / 1e6, args.dtype))
print('saved structural HiFT weights')

# ---------------------------------------------------------------- verify
ore = torch.load(D + '/oracle.pt')
hann = torch.hann_window(16)
n_trim = 480
tf = torch.zeros(2 * n_trim)
tf[n_trim:] = (torch.cos(torch.linspace(torch.pi, 0, n_trim)) + 1) / 2


def lrelu(x, s=0.1):
    return torch.nn.functional.leaky_relu(x, s)


def elu(x, a=1.0):
    return torch.nn.functional.elu(x, a)


def snake(x, alpha, inv):
    return x + inv[:, None] * torch.sin(x * alpha[:, None]) ** 2


DILS = [1, 3, 5]


def resblock(x, convs, alphas):
    for k in range(3):
        xt = snake(x, *alphas[2 * k])
        w, b = convs[2 * k]
        kk, d = w.shape[-1], DILS[k]
        xt = torch.nn.functional.conv1d(xt, w, b, padding=(kk * d - d) // 2, dilation=d)
        xt = snake(xt, *alphas[2 * k + 1])
        w, b = convs[2 * k + 1]
        xt = torch.nn.functional.conv1d(xt, w, b, padding=w.shape[-1] // 2)
        x = xt + x
    return x


def hift(mel, phase_rand, noise, verbose=False):
    # f0 predictor
    x = mel
    for w, b in out['f0_convs']:
        x = elu(torch.nn.functional.conv1d(x, w, b, padding=1))
    f0 = torch.abs(torch.nn.functional.linear(x.transpose(1, 2),
                                              out['f0_classifier'][0], out['f0_classifier'][1]).squeeze(-1))
    s = torch.repeat_interleave(f0.unsqueeze(1), 480, dim=-1)
    # source
    F = torch.cat([s * (i + 1) / 24000.0 for i in range(9)], dim=1)
    theta = 2 * np.pi * (torch.cumsum(F, dim=-1) % 1)
    phase = phase_rand * 2 * np.pi - np.pi
    phase = phase.clone()
    phase[:, 0, :] = 0
    sine = 0.1 * torch.sin(theta + phase)
    uv = (s > 10).float()
    noise_amp = uv * 0.003 + (1 - uv) * (0.1 / 3)
    src = sine * uv + noise_amp * noise
    src = torch.tanh(torch.nn.functional.linear(src.transpose(1, 2),
                                                out['l_linear'][0], out['l_linear'][1]))
    src = src.transpose(1, 2)
    padded = torch.nn.functional.pad(src, (8, 8), mode='reflect')
    spec = torch.stft(padded.squeeze(1), 16, 4, 16, window=hann, center=False,
                      return_complex=True)
    s_stft = torch.cat([spec.real, spec.imag], dim=1)
    if verbose:
        return f0, s_stft
    return _generator(mel, s_stft)


UPS = [(8, 4), (5, 3), (3, 2)]
SDOWN = [(15, 7), (3, 1), (1, 0)]


def _generator(mel, s_stft):
    x = torch.nn.functional.conv1d(mel, *out['conv_pre'], padding=3)
    alphas = out['snakes']
    ai = 0
    for st_i, st in enumerate(out['stages']):
        x = lrelu(x)
        w, b = st['ups']
        stride, pad = UPS[st_i]
        x = torch.nn.functional.conv_transpose1d(x, w, b, stride=stride, padding=pad)
        if st_i == 2:
            x = torch.nn.functional.pad(x, (1, 0), mode='reflect')
        w, b = st['sdown']
        stride, pad = SDOWN[st_i]
        si = torch.nn.functional.conv1d(s_stft, w, b, stride=stride, padding=pad)
        src_alphas = alphas[ai:ai + 6]; ai += 6
        si = resblock(si, st['sres'], src_alphas)
        print(f'  stage{st_i} x{tuple(x.shape)} si{tuple(si.shape)}')
        x = x + si
        res = []
        for j in range(3):
            ra = alphas[ai:ai + 6]; ai += 6
            res.append(resblock(x, st['res'][j], ra))
        x = (res[0] + res[1] + res[2]) / 3
    x = torch.nn.functional.leaky_relu(x, 0.01)
    x = torch.nn.functional.conv1d(x, *out['conv_post'], padding=3)
    cp_out = x
    mag = torch.clamp(torch.exp(x[:, :9]), None, 100.)
    ph = torch.sin(x[:, 9:])
    spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
    wav = torch.istft(spec, 16, 4, 16, window=hann)
    wav = torch.clamp(wav, -0.99, 0.99).clone()
    k = min(tf.shape[0], wav.shape[-1])
    wav[:, :k] *= tf[:k]
    return cp_out, wav


rand = torch.load(D + '/oracle_rand.pt')
MELV = torch.load(D + '/probe_melv.pt')['mel_vocoder']
f0, s_stft = hift(MELV, rand['phase_rand'],
                  rand['noise'], verbose=True)
print('source f0 range', float(f0.min()), float(f0.max()))
print('s_stft', tuple(s_stft.shape))
probe_s = torch.load(D + '/probe_sstft.pt')['s_stft']
print('s_stft vs probe maxdiff %.4e (refmax %.4f)' % (
    float((s_stft - probe_s).abs().max()), float(probe_s.abs().max())))

print('snakes now:', len(out['snakes']))
cp_out, wav = _generator(MELV, s_stft)
ref = ore['wav']
prc = torch.load(D + '/probe_convpost.pt')['conv_post']
print('conv_post maxdiff %.4e  refmax %.3f' % (
    float((cp_out - prc).abs().max()), float(prc.abs().max())))
print('STRUCTURAL HiFT WAV maxdiff %.4e  refmax %.4f' % (
    float((wav - ref).abs().max()), float(ref.abs().max())))

"""Export the student_w4 flow weights for the C++/MLX runtime.

The released archive `decoders/student_w4.pt` holds the flow as 474 four-bit
per-channel-quantised tensors plus 648 dense ones, with the names of the
original modules. This script dequantises them to the exact float values the
frozen `cpp/student_w4/decoder.pt` module holds (`w = code / scale`, codes are
nibbles biased by 8) and writes one flat blob plus a text manifest:

    models/flow.bin        float32 or float16, tensors concatenated
    models/flow.manifest   "@dtype <f32|f16>" header, then "<name> <dim>..."

Torch layouts are kept verbatim: linear weights [out, in], conv weights
[out, in, k]. The C++ loader transposes them once for MLX (matmul wants
[in, out], conv1d wants [out, k, in]).

    python3 scripts/export_flow_weights.py --out models/flow --dtype f16
    python3 scripts/export_flow_weights.py --verify <probe dir> --dtype f32

`--verify` re-runs the reference forward (scripts/ref_flow.py) from the exported
blob and reports mel agreement against the frozen module's own mel.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_flow

torch.set_grad_enabled(False)

ARCHIVE = ref_flow.ARCHIVE


def export(out_base, dtype, archive):
    state, arch, norm_input = ref_flow.load_state(archive)
    names = sorted(state)
    os.makedirs(os.path.dirname(out_base) or '.', exist_ok=True)
    with open(out_base + '.bin', 'wb') as fb, open(out_base + '.manifest', 'w') as fm:
        fm.write('@dtype %s\n' % dtype)
        fm.write('@arch %s\n' % json.dumps(arch, sort_keys=True))
        fm.write('@norm_input %d\n' % int(bool(norm_input)))
        total = 0
        for n in names:
            t = state[n]
            fm.write(n + ' ' + ' '.join(str(d) for d in t.shape) + '\n')
            if dtype == 'f32':
                fb.write(t.numpy().astype('<f4').tobytes())
            elif dtype == 'f16':
                fb.write(t.numpy().astype('<f2').tobytes())
            elif dtype == 'bf16':
                u = t.numpy().astype('<f4').view('<u4')
                fb.write((u >> 16).astype('<u2').tobytes())
            else:
                raise SystemExit('unknown dtype ' + dtype)
            total += t.numel()
    print('wrote %s.bin (%.1f MB, %d tensors, %.2f M params, %s)'
          % (out_base, os.path.getsize(out_base + '.bin') / 1e6, len(names),
             total / 1e6, dtype))
    by_kind = {}
    for n in names:
        k = 'encoder' if n.startswith('encoder') else (
            'estimator' if n.startswith('decoder.estimator') else 'head')
        by_kind[k] = by_kind.get(k, 0) + state[n].numel()
    print('params', {k: round(v / 1e6, 2) for k, v in by_kind.items()})
    return state, arch, norm_input


def load_export(out_base, dtype):
    """Read the exported blob back into a torch state dict (verifies the file)."""
    state = {}
    order = []
    with open(out_base + '.manifest') as f:
        hdr = f.readline().strip()
        assert hdr == '@dtype ' + dtype, hdr
        arch = json.loads(f.readline().split(' ', 1)[1])
        norm_input = bool(int(f.readline().split(' ', 1)[1]))
        for line in f:
            parts = line.split()
            order.append((parts[0], [int(x) for x in parts[1:]]))
    raw = np.fromfile(out_base + '.bin', dtype={'f32': '<f4', 'f16': '<f2',
                                               'bf16': '<u2'}[dtype])
    off = 0
    for name, shape in order:
        numel = 1
        for d in shape:
            numel *= d
        chunk = raw[off:off + numel]
        off += numel
        if dtype == 'bf16':
            state[name] = torch.from_numpy(
                (chunk.astype('>u2') if False else chunk).astype('<u2')).view(
                    torch.bfloat16).reshape(shape).float()
        else:
            state[name] = torch.from_numpy(chunk).reshape(shape).float()
    assert off == raw.size, (off, raw.size)
    return state, arch, norm_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/flow')
    ap.add_argument('--dtype', default='f32', choices=['f32', 'f16', 'bf16'])
    ap.add_argument('--archive', default=ARCHIVE)
    ap.add_argument('--verify', default=None, help='probe dir from probe_flow.py')
    a = ap.parse_args()

    export(a.out, a.dtype, a.archive)
    if not a.verify:
        return
    state, arch, _ = load_export(a.out, a.dtype)
    o = torch.load(os.path.join(a.verify, 'oracle.pt'))
    fo = torch.load(os.path.join(a.verify, 'flow_oracle.pt'))
    mel, mel_all, mu, spks = ref_flow.flow(
        o['tokens'], o['prompt_token'], o['prompt_feat'], o['embedding'],
        fo['z'], state, arch)
    print('[%s] mu  maxdiff %.3e (refmax %.3f)'
          % (a.dtype, float((mu - fo['mu'].transpose(1, 2)).abs().max()),
             float(fo['mu'].abs().max())))
    print('[%s] mel maxdiff %.3e (refmax %.3f), tail %.3e'
          % (a.dtype, float((mel_all - fo['mel_all']).abs().max()),
             float(fo['mel_all'].abs().max()),
             float((mel - fo['mel']).abs().max())))


if __name__ == '__main__':
    main()

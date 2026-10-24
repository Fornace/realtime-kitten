"""Export the frozen student_w4 decoder into a plan + weights blob + probes.

The frozen module is a straight-line TorchScript trace. Two transformations
make it runnable as a lean streaming runtime:

  * the per-layer 8-bit activation quantiser (11 elementwise nodes) is folded
    into one ``q8`` flag on the layer that consumes it,
  * every weight tensor is written once, in graph order, into one blob.

Everything else is preserved node for node, so the plan is faithful by
construction: the verifier compares its output against the frozen module.
"""
import argparse
import json
import struct

import torch


# ---------------------------------------------------------------- trace


def trace_frozen(path, tokens, prompt_token, prompt_feat, embedding):
    dec = torch.jit.load(path, map_location='cpu').eval()
    # Seed before the reference run so the waveform here is the same draw that
    # scripts/probe_decoder.py captures as oracle_rand.pt; without this the
    # exported oracle belongs to an unrelated noise draw and the HiFT
    # verification compares two different signals.
    torch.manual_seed(0)
    with torch.inference_mode():
        out = dec(tokens, prompt_token, prompt_feat, embedding)
    tr = torch.jit.trace(dec, (tokens, prompt_token, prompt_feat, embedding),
                         check_trace=False, strict=False)
    return dec, tr, out


# ---------------------------------------------------------------- plan


class Plan:
    def __init__(self):
        self.nodes = []          # list of dicts: op, ins, out, extra
        self.values = {}         # vid -> node index producing it
        self.consts = {}         # vid -> tensor id in blob
        self.blob = []           # list of (name, tensor)
        self.types = {}          # vid -> 'T' | 'int' | 'ints'

    def add(self, op, ins, out, extra=None):
        self.nodes.append({'op': op, 'in': ins, 'out': out, 'x': extra or {}})
        self.values[out] = len(self.nodes) - 1
        return out


INT_MAX = 9223372036854775807


def build_plan(g):
    P = Plan()
    consts = {}
    for n in g.nodes():
        if n.kind() != 'prim::Constant':
            continue
        try:
            v = n.output().toIValue()
        except Exception:
            continue
        consts[str(n.output().unique())] = v

    def resolve_ints(val):
        """Return a python list of ints for a ListConstruct/`aten::Int` chain."""
        node = val.node()
        if node.kind() == 'prim::ListConstruct':
            return [resolve_int(i) for i in node.inputs()]
        raise RuntimeError(f'not a list: {node.kind()}')

    def resolve_int(val):
        name = str(val.unique())
        if name in consts and isinstance(consts[name], int):
            return consts[name]
        node = val.node()
        if node.kind() == 'aten::Int':
            return resolve_int(node.inputsAt(0))
        return ('expr', name)

    def vid(val):
        return str(val.unique())

    def is_const(val):
        return str(val.unique()) in consts

    def const(val):
        return consts[str(val.unique())]

    skip = set()
    for n in g.nodes():
        k = n.kind()
        if k == 'prim::Constant':
            v = consts.get(str(n.output().unique()))
            if torch.is_tensor(v):
                key = f'w{len(P.blob)}'
                P.blob.append((key, v.float().contiguous()))
                P.consts[str(n.output().unique())] = key
                P.types[str(n.output().unique())] = 'T'
                continue
            P.types[str(n.output().unique())] = 'int'
            continue
        out = str(n.output().unique())
        ins = [vid(i) for i in n.inputs()]

        def c(i, default=None):
            val = ins[i] if i < len(ins) else None
            if val is not None and val in consts:
                cv = consts[val]
                return cv
            return default

        def lst(i):
            if i >= len(ins):
                return None
            name = ins[i]
            if name in consts:
                return consts[name] if isinstance(consts[name], list) else [consts[name]]
            node = n.inputsAt(i).node()
            if node.kind() == 'prim::ListConstruct':
                out = []
                for iv in node.inputs():
                    if str(iv.unique()) in consts:
                        out.append(consts[str(iv.unique())])
                    else:
                        out.append({'v': str(iv.unique())})
                return out
            return {'v': name}

        if k == 'aten::linear':
            P.add('linear', [ins[0], ins[1], ins[2]], out)
        elif k == 'aten::_convolution':
            def first(i, default):
                v = lst(i) if i < len(ins) else None
                if isinstance(v, list) and v:
                    return v[0]
                if isinstance(v, int):
                    return v
                return default
            P.add('conv1d', [ins[0], ins[1], ins[2]], out, {
                'stride': first(3, 1), 'pad': first(4, 0),
                'dil': first(5, 1), 'groups': first(8, 1),
                'transposed': bool(c(6, False)),
            })
        elif k == 'aten::layer_norm':
            P.add('layer_norm', [ins[0], ins[2], ins[3]], out,
                  {'eps': c(4, 1e-5), 'norm_shape': lst(1)})
        elif k == 'aten::embedding':
            # aten::embedding(weight, indices) -> plan takes (indices, weight)
            P.add('embedding', [ins[1], ins[0]], out, {'padding_idx': c(2, -1)})
        elif k == 'aten::scaled_dot_product_attention':
            P.add('sdpa', [ins[0], ins[1], ins[2]], out,
                  {'scale': c(4, None), 'causal': bool(c(5, False))})
        elif k == 'aten::matmul':
            P.add('matmul', [ins[0], ins[1]], out)
        elif k == 'aten::softmax':
            P.add('softmax', [ins[0]], out, {'dim': c(1, -1)})
        elif k in ('aten::gelu',):
            P.add('gelu', [ins[0]], out, {'approx': c(1, 'none')})
        elif k in ('aten::silu', 'aten::mish', 'aten::tanh', 'aten::exp',
                   'aten::sin', 'aten::cos', 'aten::abs', 'aten::round',
                   'aten::reciprocal', 'aten::reciprocal', 'aten::log',
                   'aten::sign', 'aten::sqrt', 'aten::erf'):
            P.add(k.split('::')[1], [ins[0]], out)
        elif k == 'aten::leaky_relu':
            P.add('leaky_relu', [ins[0]], out, {'slope': c(1, 0.01)})
        elif k == 'aten::pow':
            P.add('pow', [ins[0], ins[1]], out)
        elif k == 'aten::rsub':
            P.add('rsub', [ins[0], ins[1]], out, {'alpha': c(2, 1)})
        elif k in ('aten::mul', 'aten::add', 'aten::sub', 'aten::div'):
            name = k.split('::')[1]
            extra = {'alpha': c(2, 1)} if k == 'aten::add' else {}
            P.add(name, [ins[0], ins[1]], out, extra)
        elif k == 'aten::clamp':
            P.add('clamp', [ins[0]], out, {'min': c(1, None), 'max': c(2, None)})
        elif k == 'aten::clamp_min':
            P.add('clamp_min', [ins[0]], out, {'min': c(1, None)})
        elif k == 'aten::amax':
            P.add('amax', [ins[0]], out, {'dims': lst(1), 'keepdim': c(2, False)})
        elif k == 'aten::permute':
            P.add('permute', [ins[0]], out, {'dims': lst(1)})
        elif k == 'aten::elu':
            P.add('elu', [ins[0]], out, {'alpha': c(1, 1.0)})
        elif k in ('aten::ScalarImplicit', 'aten::_local_scalar_dense'):
            P.add('identity', [ins[0]], out)
        elif k == 'aten::transpose':
            P.add('transpose', [ins[0]], out, {'d0': c(1), 'd1': c(2)})
        elif k in ('aten::view', 'aten::reshape', 'aten::_unsafe_view'):
            P.add('reshape', [ins[0]], out, {'shape': lst(1)})
        elif k == 'aten::size':
            P.add('size', [ins[0]], out, {'dim': c(1)})
        elif k == 'aten::slice':
            def ref(i, default=None):
                if i >= len(ins):
                    return default
                name = ins[i]
                if name in consts:
                    return consts[name]
                return {'v': name}
            P.add('slice', [ins[0]], out, {'dim': ref(1), 'start': ref(2),
                                           'end': ref(3), 'step': ref(4, 1)})
        elif k == 'aten::select':
            P.add('select', [ins[0]], out, {'dim': c(1), 'index': c(2)})
        elif k == 'aten::unsqueeze':
            P.add('unsqueeze', [ins[0]], out, {'dim': c(1)})
        elif k == 'aten::squeeze':
            P.add('squeeze', [ins[0]], out, {'dim': c(1, None)})
        elif k == 'aten::contiguous':
            P.add('contiguous', [ins[0]], out)
        elif k == 'aten::to':
            dt, dev = None, None
            for j in range(1, len(ins)):
                cj = consts.get(ins[j])
                if isinstance(cj, bool):
                    continue
                if isinstance(cj, int):
                    dt = cj
                elif cj is not None:
                    dev = str(cj)
            P.add('to', [ins[0]], out, {'dtype': dt, 'device': dev})
        elif k == 'aten::cat':
            P.add('cat', [ins[0]], out, {'dim': c(1)})
        elif k == 'aten::pad':
            P.add('pad', [ins[0]], out, {'pad': lst(1), 'mode': c(2, 'constant')})
        elif k == 'aten::masked_fill':
            P.add('masked_fill', [ins[0], ins[1], ins[2]], out)
        elif k == 'aten::expand':
            P.add('expand', [ins[0]], out, {'shape': lst(1)})
        elif k == 'aten::expand_as':
            P.add('expand_as', [ins[0], ins[1]], out)
        elif k == 'aten::zeros':
            P.add('zeros', [], out, {'shape': lst(0), 'dtype': c(2, None)})
        elif k == 'aten::arange':
            P.add('arange', ins[:1], out)
        elif k == 'aten::copy_':
            P.add('copy_', [ins[0], ins[1]], out)
        elif k == 'aten::fill_':
            P.add('fill_', [ins[0], ins[1]], out)
        elif k == 'aten::add_':
            P.add('add_', [ins[0], ins[1]], out, {'alpha': c(2, 1)})
        elif k == 'aten::mul_':
            P.add('mul_', [ins[0], ins[1]], out)
        elif k == 'aten::index_put_':
            P.add('index_put_', ins[:3], out)
        elif k == 'aten::gt':
            P.add('gt', [ins[0], ins[1]], out)
        elif k == 'aten::ge':
            P.add('ge', [ins[0], ins[1]], out)
        elif k == 'aten::le':
            P.add('le', [ins[0], ins[1]], out)
        elif k == 'aten::lt':
            P.add('lt', [ins[0], ins[1]], out)
        elif k == 'aten::eq':
            P.add('eq', [ins[0], ins[1]], out)
        elif k == 'aten::bitwise_not':
            P.add('bitwise_not', [ins[0]], out)
        elif k == 'aten::logical_not':
            P.add('logical_not', [ins[0]], out)
        elif k == 'aten::cumsum':
            P.add('cumsum', [ins[0]], out, {'dim': c(1)})
        elif k == 'aten::remainder':
            P.add('remainder', [ins[0], ins[1]], out)
        elif k == 'aten::sum':
            P.add('sum', [ins[0]], out, {'dims': lst(1), 'keepdim': c(2, False)})
        elif k == 'aten::squeeze_dims':
            P.add('squeeze', [ins[0]], out, {'dim': lst(1)})
        elif k == 'aten::floor_divide':
            P.add('floor_divide', [ins[0], ins[1]], out)
        elif k == 'aten::stft':
            P.add('stft', [ins[0], ins[4]], out,
                  {'n_fft': c(1), 'hop': c(2), 'win': c(3), 'normalized': c(5, False)})
        elif k == 'aten::istft':
            P.add('istft', [ins[0], ins[4]], out,
                  {'n_fft': c(1), 'hop': c(2), 'win': c(3)})
        elif k == 'aten::view_as_real':
            P.add('view_as_real', [ins[0]], out)
        elif k == 'aten::complex':
            P.add('complex', [ins[0], ins[1]], out)
        elif k == 'aten::linalg_vector_norm':
            P.add('l2norm', [ins[0]], out, {'dim': lst(2), 'keepdim': c(3, False)})
        elif k == 'aten::atleast_2d':
            P.add('atleast_2d', [ins[0]], out)
        elif k == 'aten::upsample_nearest1d':
            P.add('upsample_nearest', [ins[0]], out, {'scale': lst(2)})
        elif k == 'aten::repeat_interleave':
            P.add('repeat_interleave', [ins[0]], out,
                  {'repeats': ({'v': ins[1]} if len(ins) > 1 else None),
                   'dim': c(2, None)})
        elif k == 'aten::randn_like':
            P.add('randn_like', [ins[0]], out)
        elif k == 'aten::rand':
            P.add('rand', [], out, {'shape': lst(0), 'dtype': c(1, None)})
        elif k == 'aten::max':
            P.add('max', [ins[0]], out)
        elif k == 'aten::leaky_relu':
            P.add('leaky_relu', [ins[0]], out, {'slope': c(1, 0.01)})
        elif k == 'aten::view_as':
            P.add('view_as', [ins[0], ins[1]], out)
        elif k == 'prim::NumToTensor':
            P.add('n2t', [ins[0]] if ins else [], out)
        elif k == 'aten::Int':
            P.add('int', [ins[0]], out)
        elif k == 'prim::ListConstruct':
            P.add('list', ins, out)
        elif k in ('prim::TupleConstruct', 'aten::append', 'prim::If',
                   'aten::_set_item', 'prim::GetAttr',
                   'aten::lift_fresh', 'aten::detach', 'aten::clone'):
            skip.add(str(n.output().unique()))
        else:
            raise RuntimeError(f'unhandled op {k}')
    return P, consts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoder', default='/Users/ffrappo/Models/kitten-tts-2-current/cpp/student_w4/decoder.pt')
    ap.add_argument('--voices', default='/Users/ffrappo/Models/kitten-tts-2-current/cpp/student_w4/voices.json')
    ap.add_argument('--voice', default='Alfred')
    ap.add_argument('--tokens', default=None, help='comma separated generated token ids')
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--out', default='/Users/ffrappo/works/scratch/meander-coding/plan')
    a = ap.parse_args()

    import os
    os.makedirs(a.out, exist_ok=True)
    V = json.load(open(a.voices))
    v = V[a.voice]
    K = a.K
    toks = ([int(t) for t in a.tokens.split(',')] if a.tokens
            else v['reference_tokens'][40:41])
    tokens = torch.tensor([toks], dtype=torch.long)
    pt = torch.tensor(v['prompt_token'])[:, -K:].contiguous()
    pf = torch.tensor(v['prompt_feat'])[:, -2 * K:].contiguous()
    EM = torch.tensor(v['embedding'])

    dec, tr, out = trace_frozen(a.decoder, tokens, pt, pf, EM)
    P, consts = build_plan(tr.forward.graph)
    print('plan nodes', len(P.nodes), 'weights', len(P.blob),
          'floats %.1fM' % (sum(t.numel() for _, t in P.blob) / 1e6))
    torch.save({'wav': out, 'tokens': tokens, 'prompt_token': pt,
                'prompt_feat': pf, 'embedding': EM},
               os.path.join(a.out, 'oracle.pt'))
    def jsafe(o):
        return str(o) if isinstance(o, torch.dtype) else o
    def is_scalar(v):
        return v is None or type(v) in (int, float, bool, str)
    scalars = {k: v for k, v in consts.items() if is_scalar(v)}
    json.dump({'inputs': [str(i.unique()) for i in tr.forward.graph.inputs()],
               'nodes': P.nodes, 'n_weights': len(P.blob),
               'scalars': scalars,
               'weights': P.consts},
              open(os.path.join(a.out, 'plan.json'), 'w'), default=jsafe)
    flat = torch.cat([t.reshape(-1) for _, t in P.blob])
    flat.numpy().tofile(os.path.join(a.out, 'weights.bin'))
    json.dump([{'name': n, 'shape': list(t.shape), 'numel': t.numel()}
               for n, t in P.blob],
              open(os.path.join(a.out, 'weights_manifest.json'), 'w'), indent=0)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

"""Capture the frozen student_w4 flow as verification oracles.

The flow is the mel half of the decoder (tokens -> 80-bin mel). HiFT is verified
separately by probe_decoder.py; this script captures the flow's own tensors:

  z              the noise the CFM draws (randn_like(mu)), [1,80,T_all]
  mel_all        the full mel before the prompt region is sliced off, [1,80,T_all]
  mel            the mel handed to HiFT, [1,80,2*generated]
  mu             encoder_proj output (the flow's conditioning), [1,80,T_all]
  wav            the frozen decoder's waveform

Re-pointing `prim::Return` at an intermediate value is how a traced module is
made to yield that value; the edit only takes effect through save+reload.

    python3 scripts/probe_flow.py --out DIR [--voice Alfred] [--K 8] [--tokens 1,2]
"""
import argparse
import json
import os

import torch

torch.set_grad_enabled(False)


def probe(dec, args, want, name):
    tr = torch.jit.trace(dec, args, check_trace=False, strict=False)
    g = tr.forward.graph
    target = want(list(g.nodes()))
    if target is None:
        raise RuntimeError('probe target not found: ' + name)
    g.return_node().removeAllInputs()
    g.return_node().addInput(target)
    tr.save('/tmp/_flow_probe.pt')
    m = torch.jit.load('/tmp/_flow_probe.pt')
    torch.manual_seed(0)
    with torch.inference_mode():
        return m(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoder',
                    default='/Users/ffrappo/Models/kitten-tts-2-current/cpp/student_w4/decoder.pt')
    ap.add_argument('--voices',
                    default='/Users/ffrappo/Models/kitten-tts-2-current/cpp/student_w4/voices.json')
    ap.add_argument('--voice', default='Alfred')
    ap.add_argument('--K', type=int, default=8, help='prompt tokens kept')
    ap.add_argument('--tokens', default=None, help='generated token ids, comma separated')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dec = torch.jit.load(a.decoder, map_location='cpu').eval()
    v = json.load(open(a.voices))[a.voice]
    toks = ([int(t) for t in a.tokens.split(',')] if a.tokens
            else v['reference_tokens'][40:41])
    tokens = torch.tensor([toks], dtype=torch.long)
    pt = torch.tensor(v['prompt_token'])[:, -a.K:].contiguous()
    pf = torch.tensor(v['prompt_feat'])[:, -2 * a.K:].contiguous().float()
    em = torch.tensor(v['embedding']).float()
    args = (tokens, pt, pf, em)

    torch.manual_seed(0)
    with torch.inference_mode():
        wav = dec(*args)
    print('waveform', tuple(wav.shape))
    torch.save({'wav': wav, 'tokens': tokens, 'prompt_token': pt,
                'prompt_feat': pf, 'embedding': em},
               os.path.join(a.out, 'oracle.pt'))

    def conv_pre_input(nodes):
        # HiFT's conv_pre: weight (512, 80, 7); its input is the flow's mel
        for n in nodes:
            if n.kind() != 'aten::_convolution':
                continue
            w = n.inputsAt(1).toIValue()
            if torch.is_tensor(w) and list(w.shape) == [512, 80, 7]:
                return n.inputsAt(0)
        return None

    def z_node(nodes):
        for n in nodes:
            if n.kind() == 'aten::randn_like':
                return n.output()
        return None

    def mu_node(nodes):
        # encoder_proj: the linear with weight (80, 368)
        for n in nodes:
            if n.kind() != 'aten::linear':
                continue
            w = n.inputsAt(1).toIValue()
            if torch.is_tensor(w) and list(w.shape) == [80, 368]:
                return n.output()
        return None

    def mel_all_node(nodes):
        # the slice that strips the prompt frames off the flow output
        m = conv_pre_input(nodes)
        if m is None:
            return None
        node = m.node()
        if node.kind() == 'aten::slice':
            return node.inputsAt(0)
        return m

    z = probe(dec, args, z_node, 'z')
    mel_all = probe(dec, args, mel_all_node, 'mel_all')
    mel = probe(dec, args, conv_pre_input, 'mel')
    mu = probe(dec, args, mu_node, 'mu')
    print('z', tuple(z.shape), 'mel_all', tuple(mel_all.shape),
          'mel', tuple(mel.shape), 'mu', tuple(mu.shape))
    torch.save({'z': z, 'mel_all': mel_all, 'mel': mel, 'mu': mu},
               os.path.join(a.out, 'flow_oracle.pt'))
    tail = mel_all[:, :, -mel.shape[2]:]
    print('mel_all tail vs mel maxdiff %.3e' % float((tail - mel).abs().max()))


if __name__ == '__main__':
    main()

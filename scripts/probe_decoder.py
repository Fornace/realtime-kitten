"""Capture intermediate tensors from the frozen decoder as verification oracles.

The frozen module is a straight-line TorchScript trace, so re-pointing its
`prim::Return` at any intermediate value yields a probe of that value. The edit
only takes effect through save+reload: mutating the in-memory graph of a traced
module is ignored by its executor.

  python3 scripts/probe_decoder.py --out /tmp/plan

Writes, all from one seeded run:
  oracle.pt          waveform, tokens, prompt tensors
  oracle_rand.pt     the noise draws the frozen module used (z, phase, noise)
  probe_mel_vocoder  the mel the vocoder is handed      [1, 80, T]
  probe_s_stft       the source feature                 [1, 18, 4T+1]
  probe_conv_post    the pre-iSTFT tensor               [1, 18, 4T+1]
"""
import argparse
import json
import os

import torch

torch.set_grad_enabled(False)

KINDS = {'mel_vocoder': (512, 80, 7), 'conv_post': (18, 64, 7)}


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
    pf = torch.tensor(v['prompt_feat'])[:, -2 * a.K:].contiguous()
    em = torch.tensor(v['embedding'])

    torch.manual_seed(0)
    with torch.inference_mode():
        wav = dec(tokens, pt, pf, em)
    torch.save({'wav': wav, 'tokens': tokens, 'prompt_token': pt,
                'prompt_feat': pf, 'embedding': em},
               os.path.join(a.out, 'oracle.pt'))
    print('waveform', tuple(wav.shape))

    picks = {}
    for rep in range(4):
        tr = torch.jit.trace(dec, (tokens, pt, pf, em), check_trace=False,
                             strict=False)
        g = tr.forward.graph
        want = None
        for n in g.nodes():
            if n.kind() == 'aten::_convolution':
                w = n.inputsAt(1).toIValue()
                if not torch.is_tensor(w):
                    continue
                s = list(w.shape)
                if rep < 3 and s == list(KINDS[list(KINDS)[rep]]):
                    want = n.inputsAt(0) if rep == 0 else n.output()
                    name = list(KINDS)[rep]
            if rep == 3 and n.kind() == 'aten::rand':
                want, name = n.output(), 'phase_rand'
        if want is not None:
            picks[name] = want
            g.return_node().removeAllInputs()
            g.return_node().addInput(want)
            tr.save('/tmp/_probe_in.pt')
            m = torch.jit.load('/tmp/_probe_in.pt')
            torch.manual_seed(0)
            with torch.inference_mode():
                picks[name] = m(tokens, pt, pf, em)
    for name, val in picks.items():
        torch.save({name: val}, os.path.join(a.out, 'probe_%s.pt' % name))
        print('probe', name, tuple(val.shape))


if __name__ == '__main__':
    main()

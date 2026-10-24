"""Structural torch reference of the student_w4 flow (tokens -> 80-bin mel).

This is the numeric spec the C++/MLX port (`src/vocoder/flow.cpp`) is written
against. It runs from the released quantised state dict
(`~/Models/kitten-tts-2-current/decoders/student_w4.pt`), dequantising the 4-bit
weights to the exact values the frozen module holds, and implements the two
numerically visible pieces of the BitNet layers:

  * 8-bit per-row activation quantisation (inference value, not just an STE),
  * the per-channel dequantised weights.

Architecture, from the archive's own `arch` field (preset "half_params"):

    encoder_output_size      368      6 Conformer layers, 4 up Conformer layers
    encoder_heads            8        d_k = 46, rel-pos ESPnet attention
    encoder_linear_units     1472
    estimator_channels       176      1 down / 12 mid / 1 up resnet, 4 transformer
    estimator_heads          8        attention inner dim 352
    estimator_head_dim       44       4 transformer blocks per resnet level

    python3 scripts/ref_flow.py --probe <dir from probe_flow.py>
"""
import argparse
import math

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)

ARCHIVE = '/Users/ffrappo/Models/kitten-tts-2-current/decoders/student_w4.pt'

# dtype used for constants this file generates (tables, ranges). Only float32
# matches the frozen module; float64 is used to measure fp32 conditioning.
DT = torch.float32


# ---------------------------------------------------------------- weights


def _unpack4(packed, numel):
    high = (packed >> 4).to(torch.int16) - 8
    low = (packed & 0x0F).to(torch.int16) - 8
    return torch.stack([high, low], dim=1).reshape(-1)[:numel].to(torch.int8)


def load_state(path=ARCHIVE):
    """Dequantise the archived state dict into plain float32 tensors."""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    state = {}
    for name, e in blob['quantised'].items():
        codes = _unpack4(e['packed'], e['numel']) if blob['bits'] == 4 else e['codes']
        scale = e['scale'].reshape(-1, *([1] * (len(e['shape']) - 1)))
        state[name] = (codes.reshape(e['shape']).float() / scale).contiguous()
    for k, v in blob['dense'].items():
        state[k] = v.float().contiguous()
    return state, blob['arch'], blob['norm_input']


# ---------------------------------------------------------------- bit layers


def q8(x):
    """BitNet 8-bit activation quantisation, per row over the last axis."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    return (x * scale).round().clamp(-128, 127) / scale


def lin(x, w, b, quant=True):
    return F.linear(q8(x) if quant else x, w, b)


def conv(x, w, b, pad=0, stride=1, dil=1, quant=True):
    """x: [B,C,T] channels-first, w: [O,C,K]."""
    if quant:
        x = q8(x.transpose(1, 2)).transpose(1, 2)
    return F.conv1d(x, w, b, stride=stride, padding=pad, dilation=dil)


def causal_conv(x, w, b, quant=True):
    """CausalConv1d: k-1 zeros on the left, no padding."""
    x = F.pad(x, (w.shape[-1] - 1, 0))
    return conv(x, w, b, 0, 1, 1, quant)


def ln(x, w, b, eps):
    return F.layer_norm(x, [w.shape[0]], w, b, eps)


# ---------------------------------------------------------------- encoder


def rel_pos_table(d_model, size, max_len=5000):
    """EspnetRelPositionalEncoding.position_encoding for one size, offset 0."""
    pos = torch.arange(0, max_len, dtype=DT).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=DT)
                    * -(math.log(10000.0) / d_model))
    pos_p = torch.zeros(max_len, d_model, dtype=DT)
    neg_p = torch.zeros(max_len, d_model, dtype=DT)
    pos_p[:, 0::2] = torch.sin(pos * div)
    pos_p[:, 1::2] = torch.cos(pos * div)
    neg_p[:, 0::2] = torch.sin(-1 * pos * div)
    neg_p[:, 1::2] = torch.cos(-1 * pos * div)
    pe = torch.cat([torch.flip(pos_p, [0]).unsqueeze(0), neg_p[1:].unsqueeze(0)], 1)
    mid = pe.size(1) // 2
    return pe[:, mid - size + 1: mid + size]


def rel_shift(x):
    B, H, T, W = x.shape
    zero_pad = torch.zeros(B, H, T, 1, dtype=x.dtype)
    xp = torch.cat([zero_pad, x], dim=-1).view(B, H, W + 1, T)
    return xp[:, :, 1:].view(B, H, T, W)[:, :, :, :W // 2 + 1]


def conformer_layer(x, pos_emb, p, eps=1e-12):
    """RelPositionMultiHeadedAttention + PositionwiseFeedForward, pre-norm."""
    h = p['pos_bias_u'].shape[0]
    d = p['pos_bias_u'].shape[1]
    r = ln(x, p['norm_mha.weight'], p['norm_mha.bias'], eps)
    q = lin(r, p['linear_q.weight'], p['linear_q.bias']).view(1, -1, h, d).transpose(1, 2)
    k = lin(r, p['linear_k.weight'], p['linear_k.bias']).view(1, -1, h, d).transpose(1, 2)
    v = lin(r, p['linear_v.weight'], p['linear_v.bias']).view(1, -1, h, d).transpose(1, 2)
    q = q.transpose(1, 2)                                   # [1,T,h,d]
    pb = lin(pos_emb, p['linear_pos.weight'], None).view(1, -1, h, d).transpose(1, 2)
    qu = (q + p['pos_bias_u']).transpose(1, 2)               # [1,h,T,d]
    qv = (q + p['pos_bias_v']).transpose(1, 2)
    ac = torch.matmul(qu, k.transpose(-2, -1))
    bd = torch.matmul(qv, pb.transpose(-2, -1))
    if ac.shape != bd.shape:
        bd = rel_shift(bd)
    scores = (ac + bd) / math.sqrt(d)
    attn = torch.softmax(scores, dim=-1)
    y = torch.matmul(attn, v).transpose(1, 2).reshape(1, -1, h * d)
    x = x + lin(y, p['linear_out.weight'], p['linear_out.bias'])
    r = ln(x, p['norm_ff.weight'], p['norm_ff.bias'], eps)
    r = F.silu(lin(r, p['w_1.weight'], p['w_1.bias']))
    x = x + lin(r, p['w_2.weight'], p['w_2.bias'])
    return x


def enc_layer_params(state, prefix):
    g = lambda k: state[prefix + k]
    return {
        'norm_mha.weight': g('norm_mha.weight'), 'norm_mha.bias': g('norm_mha.bias'),
        'linear_q.weight': g('self_attn.linear_q.weight'),
        'linear_q.bias': g('self_attn.linear_q.bias'),
        'linear_k.weight': g('self_attn.linear_k.weight'),
        'linear_k.bias': g('self_attn.linear_k.bias'),
        'linear_v.weight': g('self_attn.linear_v.weight'),
        'linear_v.bias': g('self_attn.linear_v.bias'),
        'linear_out.weight': g('self_attn.linear_out.weight'),
        'linear_out.bias': g('self_attn.linear_out.bias'),
        'linear_pos.weight': g('self_attn.linear_pos.weight'),
        'pos_bias_u': g('self_attn.pos_bias_u'),
        'pos_bias_v': g('self_attn.pos_bias_v'),
        'norm_ff.weight': g('norm_ff.weight'), 'norm_ff.bias': g('norm_ff.bias'),
        'w_1.weight': g('feed_forward.w_1.weight'), 'w_1.bias': g('feed_forward.w_1.bias'),
        'w_2.weight': g('feed_forward.w_2.weight'), 'w_2.bias': g('feed_forward.w_2.bias'),
    }


def pre_lookahead(x, state, prefix='encoder.pre_lookahead_layer.'):
    y = x.transpose(1, 2)                        # channels-first
    y = F.pad(y, (0, 3))
    y = F.leaky_relu(conv(y, state[prefix + 'conv1.weight'], state[prefix + 'conv1.bias']))
    y = F.pad(y, (2, 0))
    y = conv(y, state[prefix + 'conv2.weight'], state[prefix + 'conv2.bias'])
    return y.transpose(1, 2) + x


def encoder_embed(x, state, prefix, d_model):
    """LinearNoSubsampling.out: Linear + LayerNorm, then the sqrt(d) scale."""
    x = lin(x, state[prefix + 'out.0.weight'], state[prefix + 'out.0.bias'])
    x = ln(x, state[prefix + 'out.1.weight'], state[prefix + 'out.1.bias'], 1e-5)
    return x * math.sqrt(d_model)


def encoder(x, state, d_model, n_blocks, n_up):
    x = encoder_embed(x, state, 'encoder.embed.', d_model)
    x = pre_lookahead(x, state)
    pos = rel_pos_table(d_model, x.shape[1])
    for i in range(n_blocks):
        x = conformer_layer(x, pos, enc_layer_params(state, 'encoder.encoders.%d.' % i))
    # up_layer: nearest x2, pad 4 left, conv k=5
    y = torch.repeat_interleave(x.transpose(1, 2), 2, dim=-1)
    y = F.pad(y, (4, 0))
    y = conv(y, state['encoder.up_layer.conv.weight'], state['encoder.up_layer.conv.bias'])
    x = y.transpose(1, 2)
    x = encoder_embed(x, state, 'encoder.up_embed.', d_model)
    pos = rel_pos_table(d_model, x.shape[1])
    for i in range(n_up):
        x = conformer_layer(x, pos, enc_layer_params(state, 'encoder.up_encoders.%d.' % i))
    return ln(x, state['encoder.after_norm.weight'], state['encoder.after_norm.bias'], 1e-5)


# ---------------------------------------------------------------- estimator


def sinusoid_pos_emb(t, dim, scale=1000.0):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, dtype=DT) * -emb)
    emb = scale * t.unsqueeze(1) * emb.unsqueeze(0)
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


def time_embed(t, r, state, prefix='decoder.estimator.'):
    ts = sinusoid_pos_emb(t, 320)
    t_emb = lin(ts, state[prefix + 'time_mlp.linear_1.weight'],
                state[prefix + 'time_mlp.linear_1.bias'])
    t_emb = F.silu(t_emb)
    t_emb = lin(t_emb, state[prefix + 'time_mlp.linear_2.weight'],
                state[prefix + 'time_mlp.linear_2.bias'])
    rs = sinusoid_pos_emb(r, 320)
    r_emb = lin(rs, state[prefix + 'time_mlp.linear_1.weight'],
                state[prefix + 'time_mlp.linear_1.bias'])
    r_emb = F.silu(r_emb)
    r_emb = lin(r_emb, state[prefix + 'time_mlp.linear_2.weight'],
                state[prefix + 'time_mlp.linear_2.bias'])
    return lin(torch.cat([t_emb, r_emb], dim=1), state[prefix + 'time_embed_mixer.weight'], None)


def causal_block(x, temb, state, prefix, dim_out):
    """CausalBlock1D: causal conv, LayerNorm over channels, Mish; masked."""
    y = causal_conv(x, state[prefix + 'block.0.weight'], state[prefix + 'block.0.bias'])
    y = ln(y.transpose(1, 2), state[prefix + 'block.2.weight'],
           state[prefix + 'block.2.bias'], 1e-5).transpose(1, 2)
    return F.mish(y)


def resnet(x, temb, state, prefix, dim_out):
    h = causal_block(x, temb, state, prefix + 'block1.', dim_out)
    h = h + lin(F.mish(temb), state[prefix + 'mlp.1.weight'],
                state[prefix + 'mlp.1.bias']).unsqueeze(-1)
    h = causal_block(h, temb, state, prefix + 'block2.', dim_out)
    return h + F.conv1d(x, state[prefix + 'res_conv.weight'],
                        state[prefix + 'res_conv.bias'])


def transformer_block(x, state, prefix, heads, head_dim):
    """BasicTransformerBlock: self attention + GELU feed-forward, both pre-norm."""
    n = x.shape[1]
    inner = heads * head_dim
    r = ln(x, state[prefix + 'norm1.weight'], state[prefix + 'norm1.bias'], 1e-5)
    q = lin(r, state[prefix + 'attn1.to_q.weight'], None).view(1, n, heads, head_dim)
    k = lin(r, state[prefix + 'attn1.to_k.weight'], None).view(1, n, heads, head_dim)
    v = lin(r, state[prefix + 'attn1.to_v.weight'], None).view(1, n, heads, head_dim)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    a = torch.softmax(s, dim=-1)
    y = torch.matmul(a, v).transpose(1, 2).reshape(1, n, inner)
    x = x + lin(y, state[prefix + 'attn1.to_out.0.weight'], None)
    r = ln(x, state[prefix + 'norm3.weight'], state[prefix + 'norm3.bias'], 1e-5)
    r = F.gelu(lin(r, state[prefix + 'ff.net.0.proj.weight'], state[prefix + 'ff.net.0.proj.bias']))
    x = x + lin(r, state[prefix + 'ff.net.2.weight'], state[prefix + 'ff.net.2.bias'])
    return x


def estimator(x, mu, spks, cond, mask, t, r, state, arch):
    """ConditionalDecoder.forward for a single-channel (non-hierarchical) shape."""
    P = 'decoder.estimator.'
    heads, head_dim = arch['estimator_num_heads'], arch['estimator_attention_head_dim']
    temb = time_embed(t, r, state)
    x = torch.cat([x, mu, spks.unsqueeze(-1).expand(-1, -1, mu.shape[-1]), cond], dim=1)
    hiddens = []
    x = resnet(x, temb, state, P + 'down_blocks.0.0.', arch['estimator_channels'])
    T = x.shape[-1]
    x = x.transpose(1, 2).contiguous()
    for j in range(arch['estimator_n_blocks']):
        x = transformer_block(x, state, P + 'down_blocks.0.1.%d.' % j, heads, head_dim)
    x = x.transpose(1, 2).contiguous()
    hiddens.append(x)
    x = causal_conv(x, state[P + 'down_blocks.0.2.weight'], state[P + 'down_blocks.0.2.bias'])

    for i in range(arch['estimator_num_mid_blocks']):
        pp = P + 'mid_blocks.%d.' % i
        x = resnet(x, temb, state, pp + '0.', arch['estimator_channels'])
        x = x.transpose(1, 2).contiguous()
        for j in range(arch['estimator_n_blocks']):
            x = transformer_block(x, state, pp + '1.%d.' % j, heads, head_dim)
        x = x.transpose(1, 2).contiguous()

    skip = hiddens.pop()
    x = torch.cat([x[:, :, :skip.shape[-1]], skip], dim=1)
    pp = P + 'up_blocks.0.'
    x = resnet(x, temb, state, pp + '0.', arch['estimator_channels'])
    x = x.transpose(1, 2).contiguous()
    for j in range(arch['estimator_n_blocks']):
        x = transformer_block(x, state, pp + '1.%d.' % j, heads, head_dim)
    x = x.transpose(1, 2).contiguous()
    x = causal_conv(x, state[pp + '2.weight'], state[pp + '2.bias'])
    x = causal_block(x, temb, state, P + 'final_block.', arch['estimator_channels'])
    return F.conv1d(x, state[P + 'final_proj.weight'], state[P + 'final_proj.bias'], 1)


# ---------------------------------------------------------------- flow


def flow(tokens, prompt_token, prompt_feat, embedding, z, state, arch,
         n_steps=1, verbose=False):
    """CausalMaskedDiffWithXvec.inference with meanflow, one Euler step."""
    em = F.normalize(torch.atleast_2d(embedding), dim=1)
    spks = F.linear(em, state['spk_embed_affine_layer.weight'],
                    state['spk_embed_affine_layer.bias'])          # [1,80]
    tok = torch.cat([prompt_token, tokens], dim=1)
    x = F.embedding(tok.long(), state['input_embedding.weight'])
    d_model = arch['encoder_output_size']
    h = encoder(x, state, d_model, arch['encoder_num_blocks'],
                arch['encoder_num_up_blocks'])
    if verbose:
        print('  encoder out', tuple(h.shape))
    mu = lin(h, state['encoder_proj.weight'], state['encoder_proj.bias'])  # [1,T,80]
    mu = mu.transpose(1, 2).contiguous()
    mel_len1 = prompt_feat.shape[1]
    cond = torch.zeros(1, 80, mu.shape[-1], dtype=mu.dtype)
    cond[:, :, :mel_len1] = prompt_feat.transpose(1, 2)
    mask = torch.ones(1, 1, mu.shape[-1], dtype=mu.dtype)
    xx = z
    for i in range(n_steps):
        t = torch.tensor([i / n_steps], dtype=mu.dtype)
        r = torch.tensor([(i + 1) / n_steps], dtype=mu.dtype)
        dxdt = estimator(xx, mu, spks, cond, mask, t, r, state, arch)
        xx = xx + (r - t) * dxdt
    return xx[:, :, mel_len1:], xx, mu, spks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', required=True)
    ap.add_argument('--archive', default=ARCHIVE)
    a = ap.parse_args()
    import os
    state, arch, norm_input = load_state(a.archive)
    print('arch', arch, 'norm_input', norm_input)
    o = torch.load(os.path.join(a.probe, 'oracle.pt'))
    fo = torch.load(os.path.join(a.probe, 'flow_oracle.pt'))
    mel, mel_all, mu, spks = flow(o['tokens'], o['prompt_token'], o['prompt_feat'],
                                  o['embedding'], fo['z'], state, arch, verbose=True)
    print('mel', tuple(mel.shape), 'ref', tuple(fo['mel'].shape))
    print('mu maxdiff %.3e  refmax %.3f' % (float((mu - fo['mu'].transpose(1, 2)).abs().max()),
                                            float(fo['mu'].abs().max())))
    print('mel maxdiff %.3e  refmax %.3f' % (float((mel_all - fo['mel_all']).abs().max()),
                                             float(fo['mel_all'].abs().max())))
    print('mel(tail) maxdiff %.3e' % float((mel - fo['mel']).abs().max()))


if __name__ == '__main__':
    main()

# Streaming HiFT vocoder (Metal / MLX)

Mel spectrogram to 24 kHz waveform for the kitten-tts-2 `student_w4` decoder.
This is the vocoder half of the streaming decode path: it takes the flow's mel
frames for one chunk and returns audio, with the harmonic source phase carried
across chunk boundaries so concatenated chunks have no phase step.

The flow (Conformer encoder + MeanFlow estimator) is not ported here; see
`Status` below.

## Layout

    src/vocoder/hift.h          public API
    src/vocoder/hift.cpp        weights, source generator, conv stack, iSTFT
    src/vocoder/hift_stream.cpp CLI: decode one chunk, report latency
    scripts/export_decoder_plan.py   frozen decoder -> op plan + weight blob
    scripts/probe_decoder.py         frozen decoder -> verification tensors
    scripts/export_hift_weights.py   plan + probes -> models/hift.{bin,manifest}
    models/hift.{bin,manifest}       vocoder weights (83 MB fp32, git-ignored)

Build: `make` (needs Homebrew `mlx`, C++20).

## Structure

Transcribed from the frozen HiFTNet generator, not from a graph interpreter,
because per-op dispatch cost is what decides whether this runs in time:

    f0 = |Linear(ELU(5x Conv1d 512ch, k=3))|          ConvRNNF0Predictor
    s  = harmonic sine source (9 harmonics, cumsum phase, voiced/unvoiced noise)
    u  = tanh(Linear(s));  stft(u, n_fft=16, hop=4, hann) -> 18 channels
    x  = conv_pre(mel)  ->  3 x [transposed conv, reflect pad, add source
                                branch resblock, mean of 3 resblocks]
    x  = conv_post(x)   ->  magnitude = exp(x[:9]), phase = sin(x[9:])
    wav = iSTFT(16, hop=4, hann) -> clamp(-0.99, 0.99) -> 960-sample trim ramp

The conv stack runs on Metal through MLX. The 16-point STFT/iSTFT and the sine
source are scalar CPU code: they are ~0.1% of the arithmetic, and keeping the
phase accumulator in scalar code is what makes chunk continuity exact.

Streaming state per utterance: the 9 harmonic fractional phases (`phase_acc`,
continuing the `cumsum(f0)` instead of restarting it), plus the mel frames of
left context the caller keeps for the conv receptive field.

## Verification

The frozen `decoder.pt` is the reference. Each stage was checked against
tensors captured from it (`scripts/probe_decoder.py`), same seed, same voice
(`Alfred`, prompt truncated to K=8 tokens, one generated token):

| stage | reference | max abs difference | signal max |
|---|---|---|---|
| mel handed to the vocoder | frozen module | 0.0 | 13.7 |
| source feature `s_stft` | frozen module | 1.1e-08 | 0.048 |
| `conv_post` (pre-iSTFT) | frozen module | 3.3e-03 | 1.82 |
| waveform | frozen module | <= 1.0e-04 | 0.0145 |

Waveform correlation is 0.999989. The residual is fp32 convolution ordering
(MLX kernels reduce in a different order than CPU torch); it is not a
structural difference.

The torch reference used to build the weights reproduces the frozen module to
8e-08 on the waveform, so the structure and the weight binding are exact; only
the GPU arithmetic differs.

## Measured latency (M-series, MLX 0.32.4, fp32 weights)

One call = one chunk. `T` is mel frames (2 frames per generated codec token).

| T | tokens | audio | median | best | RTF |
|---|---|---|---|---|---|
| 1 | 0.5 | 20 ms | 4.95 ms | 4.83 ms | 0.248 |
| 2 | 1 | 40 ms | 5.10 ms | 5.00 ms | 0.128 |
| 4 | 2 | 80 ms | 5.47 ms | 5.25 ms | 0.068 |
| 8 | 4 | 160 ms | 5.87 ms | 5.70 ms | 0.037 |
| 12 | 6 | 240 ms | 6.54 ms | 6.21 ms | 0.027 |
| 24 | 12 | 480 ms | 7.84 ms | 7.68 ms | 0.016 |
| 48 | 24 | 960 ms | 11.62 ms | 10.61 ms | 0.012 |

Fixed cost ~4.8 ms, marginal ~0.14 ms per mel frame. The floor is weight
traffic: 83 MB of fp32 weights per call. Halving that with bf16 weights is the
obvious next step (not tested yet). RTF is below 1 from a single mel frame up,
so the vocoder is never the streaming bottleneck; the 40 ms of audio produced
per 5 ms call is 8x real time.

## Status

Done and measured: HiFT on Metal, streaming-capable source phase, exact
verification against the frozen decoder.

Not done: the flow (Conformer encoder + 12-block MeanFlow estimator) is still
executed by the exported plan / Python reference path, not by this module. For
context, the measured CPU split at K=8 prompt tokens and one generated token is
~29 ms flow + ~11 ms HiFT, so the flow is where the remaining latency lives.
Porting it means the same treatment: structural transcription of the 6
Conformer layers and 20 estimator blocks with int4 weights, which is what the
plan blob and the probe tensors here were built to verify against.

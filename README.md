# realtime-kitten

> **Retired 2026-11-08.** Owner decision: Pocket is the one TTS (better multilanguage, already native in `fornace-talks`, reference `~/Models/fornace-pocket-current`). Nothing links this engine; the Kitten-TTS 2 weights (`~/Models/kitten-tts-2`, `kitten-tts-2-current`) were removed from this Mac. The repository stays as source and measurement history; running it again needs the upstream Kitten-TTS 2 download (Hugging Face revision `c93cb7c271baa51d9ae8204d5277988906f235a2`) and this repository's export scripts.

Native C++20 / Metal 4.1 streaming speech synthesis engine for **Kitten-TTS 2** on Apple Silicon, delivering **single-digit millisecond (`7.87 - 8.44 ms`) Time-To-First-Audio (TTFA)** across 16 languages (including Italian, English, French, German, and Spanish) with 115 built-in voices and native expression controls (`[joyful]`, `[excited]`, `<laugh>`, `<sigh>`, `(((emphasis)))`).

## Architecture

1. **2-Bit Ternary Qwen3-28L Speech LM (`src/lm/`, `kitten_lm.metal`):**
   - Unpacks the lossless 5-trits-per-byte `lm/model-ternary.safetensors` checkpoint (`group_size=128`) into a k-blocked 2-bit tile layout (`352.3 MB` weights + `22.0 MB` BF16 scales).
   - Slices the tied `lm_head` from `158,241` rows (`648 MB`) down to only the **`6,572` active speech and control tokens (`[151669..158240]`, `26.9 MB`)**.
   - Pre-bakes and caches the 28-layer GPU KV state of the active voice's reference prompt (`286` tokens) once per voice (`0.00 ms` voice prefill per utterance).
   - Supports overlapped text prefill (`rtk_prefill_text_Async`) while the upstream LLM streams tokens, plus immediate GPU top-k/top-p sampling of Token 0 (`sample_first_token` in **`0.19 - 0.27 ms`**) before deferring the next step's 28-layer forward pass into the streaming chunk loop.
2. **Fused FP16 1-Step MeanFlow (`student_w4`) + HiFT Streaming Vocoder (`src/vocoder/`):**
   - Structural C++20 / Metal transcription of the 10-layer UpsampleConformerEncoder, 1-step ConditionalDecoder (`student_w4`), ConvRNNF0Predictor, and 3-stage HiFTNet vocoder with custom fused Metal kernels (`fused_gemm`, `fused_attn`, `fused_enc_attn`, `conv_fused`, `conv_ln_mish`).
   - Mel SNR against the frozen reference `decoder.pt` is **44.7 dB** (`rms = 0.034`), and HiFT waveform correlation is **0.9999985** (`maxdiff = 6.2e-5`).
   - First micro-chunk (`1` token = `40 ms` audio at 24 kHz) decodes in **`7.43 - 7.80 ms`** on M5 Max, and subsequent 8-token streaming chunks (`320 ms` audio) decode in **`13.5 ms`** (`RTF = 0.042`, 24x faster than real-time) with continuous harmonic phase and 480-sample overlap crossfading.

## Measured End-to-End Performance (Apple M5 Max, 24 kHz)

| Language / Voice | Input Prompt | First Token LM | First Chunk S3 (Flow+HiFT) | **First PCM (TTFA)** | Total RTF | Orukeet ASR Verification |
|---|---|---|---|---|---|---|
| **Italian** (`Italian`) | `[joyful] Ciao! <laugh> Oggi testiamo il nuovo motore vocale in tempo reale su Metal.` | `0.25 ms` | `8.08 ms` | **`8.35 ms`** | `0.192` | `'Ciao! Oggi testiamo il nuovo motore vocale in tempo reale su metal.'` |
| **Italian** (`ItalianGondolier`) | `[excited] Buongiorno a tutti! Il sistema risponde con una latenza davvero (((incredibile))).` | `0.27 ms` | `7.78 ms` | **`8.06 ms`** | `0.191` | `'Buongiorno a tutti, il sistema risponde con una latenza davvero incredibile.'` |
| **English** (`Kiki`) | `[joyful] We won the grant <laugh> I can (((hardly))) believe it!` | `0.25 ms` | `7.88 ms` | **`8.14 ms`** | `0.189` | `'We won the grant. Ha ha, I can hardly believe it.'` |
| **French** (`French`) | `[joyful] Bonjour! <laugh> Nous testons le moteur vocal en temps réel.` | `0.27 ms` | `8.16 ms` | **`8.44 ms`** | `0.188` | `'Bonjour, nous testons le moteur vocal en temps réel.'` |
| **German** (`German`) | `[excited] Guten Morgen! Wir testen die Sprachsynthese in Echtzeit.` | `0.19 ms` | `7.67 ms` | **`7.87 ms`** | `0.178` | `'Guten Morgen. Wir testen die Sprachsynthese in Echtzeit.'` |
| **Spanish** (`SpanishAbuela`) | `[joyful] ¡Hola! Hoy vamos a preparar algo muy especial.` | `0.27 ms` | `7.73 ms` | **`8.01 ms`** | `0.184` | `'Hola, hoy vamos a preparar algo muy especial.'` |

## Build and Usage

```sh
make -j8
./build/realtime_kitten_cli \
  --voice Italian \
  --text "[joyful] Ciao! <laugh> Oggi testiamo il nuovo motore vocale in tempo reale su Metal." \
  --output out.wav
```

### C99 Shared Library (`include/realtime_kitten.h`, `build/librealtime_kitten.dylib`)

Link `build/librealtime_kitten.dylib` and include `include/realtime_kitten.h` to integrate into Pi extensions, macOS apps, or game engines.

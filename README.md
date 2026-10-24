# realtime-kitten

Low-latency streaming decoder for kitten-tts-2 (`student_w4` MeanFlow + HiFT) on
Metal via MLX C++.

    src/vocoder/   flow (tokens -> mel), HiFT vocoder (mel -> 24 kHz), streaming API
    scripts/       weight export + verification probes from the frozen decoder
    models/        exported weights (git-ignored)

`make` builds `build/s3_decode` (end-to-end, latency table) and
`build/hift_stream` (vocoder-only probe). See `src/vocoder/README.md` for the
structure, the verification numbers and the measured latency, including what the
current 14 ms first-chunk latency is made of.

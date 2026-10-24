# realtime-kitten

Low-latency streaming decoder for kitten-tts-2 (`student_w4` MeanFlow + HiFT).

    src/vocoder/   HiFT vocoder on Metal (MLX), streaming-capable
    scripts/       weight export + verification probes from the frozen decoder
    models/        exported weights (git-ignored)

See `src/vocoder/README.md` for structure, verification numbers and measured
latency.

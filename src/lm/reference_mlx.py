#!/usr/bin/env python3
"""Golden logits for the KittenTTS 2 ternary speech LM, from the package's own MLX stack.

The C++/Metal engine (lm_ternary.mm) is checked against the files this writes:
identical prompt ids, identical teacher-forced tokens, one float32 file of the
6,572-row logit slice per step.

    python3 reference_mlx.py --out /Users/ffrappo/works/artifacts/realtime-kitten/lm-parity

Two dtype variants are written: fp32 and bf16. They are not alternative models; the
packed ternary weights are bit-identical and only the activation dtype changes. fp32
is the exact reference the Metal engine reproduces (its own arithmetic is fp32), and
bf16 is what the published backend runs, so the fp32-vs-bf16 spread printed at the end
is the noise floor of the shipped implementation.

fp16 is deliberately not offered: this checkpoint's residual stream reaches ~6.6e5,
far outside fp16 range, and an fp16 forward overflows to NaN by layer 10.

The model, weight loader, prompt assembly and sampling chain are imported from the
published package rather than re-derived, so a parity pass here means parity with
the shipped implementation.
"""

import argparse
import json
import os
import sys

import numpy as np

PACKAGE = os.environ.get("KITTENML_PACKAGE",
                         "/Users/ffrappo/works/artifacts/realtime-kitten/pkg/unpacked")
MODEL_DIR = "/Users/ffrappo/Models/kitten-tts-2-current"
LM_DIR = os.path.join(MODEL_DIR, "lm")
CHECKPOINT = os.path.join(LM_DIR, "model-ternary.safetensors")
VOICES = os.path.join(MODEL_DIR, "cpp/student_w4/voices.json")
VOICE = "Bruno"
TEXT = "The quick brown fox jumps over the lazy dog."
STEPS = 8

SLICE_START = 151669
SLICE_ROWS = 6572
SPECIAL = dict(speech_start=151669, speech_end=151670, text_start=151671, text_end=151672,
               start=151673, stop=151674, final_seg=158236, ref_speech_start=158237,
               ref_speech_end=158238, ref_text_start=158239, ref_text_end=158240,
               audio_base=151675, audio_tokens=6561)
DECODE = dict(temperature=0.8, top_k=50, top_p=0.8, min_p=0.0,
              repetition_penalty=1.1, repetition_window=50,
              token_run_penalty=1.3, token_run_grace=10)


def build_prompt(tokenizer, voice):
    """The reference prefix followed by the target segment, per prompt.py."""
    transcript_ids = tokenizer.encode(voice["transcript"].strip(), add_special_tokens=False)
    audio_ids = [SPECIAL["audio_base"] + int(t) for t in voice["reference_tokens"]]
    prefix = ([SPECIAL["start"], SPECIAL["ref_text_start"], *transcript_ids,
               SPECIAL["ref_text_end"], SPECIAL["ref_speech_start"], *audio_ids,
               SPECIAL["ref_speech_end"]])
    text_ids = tokenizer.encode(TEXT, add_special_tokens=False)
    seg = [SPECIAL["text_start"], *text_ids, SPECIAL["final_seg"], SPECIAL["speech_start"]]
    return prefix + seg, prefix, transcript_ids, text_ids


def _module(name, path):
    """Load one package file directly: the package __init__ pulls in the audio stack."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load(mlx_dtype):
    import mlx.core as mx
    from transformers import AutoTokenizer
    mlx_dir = os.path.join(PACKAGE, "kittenml/kittentts2/mlx")
    load_lm_weights = _module("kitten_loader", os.path.join(mlx_dir, "loader.py")).load_lm_weights
    KittenLM = _module("kitten_model", os.path.join(mlx_dir, "model.py")).KittenLM

    dtype = {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}[mlx_dtype]
    tokenizer = AutoTokenizer.from_pretrained(LM_DIR)
    dense, quantised, group_size = load_lm_weights(CHECKPOINT, dtype=dtype)
    with open(os.path.join(LM_DIR, "config.json")) as handle:
        config = json.load(handle)
    model = KittenLM.from_config(config, quantised, group_size, spk_dim=512).load_dense(dense)
    model.eval()
    mx.eval(model)
    return mx, tokenizer, model


def slice_logits(mx, logits):
    """Full-vocab logits (batch, vocab) -> float32 of the active speech/control range."""
    rows = logits[0, SLICE_START:SLICE_START + SLICE_ROWS].astype(mx.float32)
    return np.asarray(rows, dtype=np.float32)


def run_variant(mlx_dtype, out_dir):
    mx, tokenizer, model = load(mlx_dtype)
    voice = json.load(open(VOICES))[VOICE]
    prompt, prefix, transcript_ids, text_ids = build_prompt(tokenizer, voice)
    speaker = np.asarray(voice["speaker"], np.float32)

    cache = model.new_cache()
    embeddings = model.embed(prompt)
    projected = mx.array(speaker).astype(embeddings.dtype).reshape(1, 1, -1)
    embeddings = mx.concatenate([projected, embeddings[:, 1:]], axis=1)
    logits = model(embeddings, cache)
    mx.eval(logits)

    step_logits, forced = [], []
    for _ in range(STEPS + 1):
        scores = slice_logits(mx, logits)
        local = int(np.argmax(scores))
        token = SLICE_START + local
        step_logits.append(scores)
        forced.append(token)
        if len(step_logits) == STEPS + 1:
            break
        logits = model(model.embed([token]), cache)
        mx.eval(logits)

    os.makedirs(out_dir, exist_ok=True)
    for i in range(STEPS + 1):
        with open(os.path.join(out_dir, "step%d_logits.f32" % i), "wb") as handle:
            handle.write(step_logits[i].tobytes())
    write_scores(out_dir, step_logits[0], prompt)
    return dict(prompt=prompt, prefix=prefix, transcript_ids=transcript_ids,
                text_ids=text_ids, logits=step_logits, forced=forced[:STEPS])


def write_scores(out_dir, logits, prompt):
    """The decode-time chain applied to the slice, dropped positions as -inf."""
    s = logits.astype(np.float32).copy()
    lo, hi = SPECIAL["audio_base"], SPECIAL["audio_base"] + SPECIAL["audio_tokens"]
    last = prompt[-1]
    run = 0
    for t in reversed(prompt):
        if t != last:
            break
        run += 1
    if lo <= last < hi and run >= DECODE["token_run_grace"]:
        s[last - SLICE_START] -= (float(run - DECODE["token_run_grace"] + 1)
                                  * DECODE["token_run_penalty"])
    hist = prompt[max(0, len(prompt) - DECODE["repetition_window"]):]
    exempt = {SPECIAL["speech_end"], SPECIAL["stop"]}
    penalty = DECODE["repetition_penalty"]
    for t in hist:
        if t in exempt:
            continue
        j = t - SLICE_START
        if 0 <= j < SLICE_ROWS:
            s[j] = s[j] * penalty if s[j] < 0 else s[j] / penalty
    s = s / DECODE["temperature"]
    k = min(DECODE["top_k"], s.shape[0])
    kth = np.sort(s)[-k]
    s = np.where(s < kth, -np.inf, s)
    order = np.argsort(s)
    ordered = s[order]
    e = np.exp(ordered - np.max(ordered))
    cumulative = np.cumsum(e / e.sum())
    drop = cumulative <= (1.0 - DECODE["top_p"])
    drop[-1] = False
    s[order[drop]] = -np.inf
    with open(os.path.join(out_dir, "scores_step0.f32"), "wb") as handle:
        handle.write(s.astype(np.float32).tobytes())


def write_all(out, results):
    ref = results["f32"]
    prompt = ref["prompt"]
    meta = dict(text=TEXT, voice=VOICE, prompt_ids=prompt, prompt_len=len(prompt),
                voice_prefix_len=len(ref["prefix"]),
                text_span=[len(ref["prefix"]) + 1, len(prompt) - 2],
                transcript_ids=ref["transcript_ids"], text_ids=ref["text_ids"],
                forced_tokens=[dict(local=t - SLICE_START, vocab=t) for t in ref["forced"]],
                slice_start=SLICE_START, slice_rows=SLICE_ROWS, decode=DECODE)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=1)
    with open(os.path.join(out, "tokens_bruno.txt"), "w") as handle:
        handle.write(" ".join(str(t) for t in ref["transcript_ids"]))
    with open(os.path.join(out, "text_ids.txt"), "w") as handle:
        handle.write(" ".join(str(t) for t in ref["text_ids"]))

    for tag in ("f32", "bf16"):
        r = results[tag]
        print(tag, "forced tokens:", r["forced"],
              "prefill argmax local", r["forced"][0] - SLICE_START)
    a = results["f32"]["logits"][0]
    b = results["bf16"]["logits"][0]
    print("max |f32-bf16| step0 logits: %.5f" % float(np.max(np.abs(a - b))))
    print("mean|f32-bf16| step0 logits: %.6f" % float(np.mean(np.abs(a - b))))
    print("logit range step0 f32: [%.3f, %.3f]" % (float(a.min()), float(a.max())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/Users/ffrappo/works/artifacts/realtime-kitten/lm-parity")
    args = parser.parse_args()

    results = {}
    for tag, mlx_dtype in (("f32", "float32"), ("bf16", "bfloat16")):
        out_dir = os.path.join(args.out, tag)
        results[tag] = run_variant(mlx_dtype, out_dir)
    write_all(args.out, results)


if __name__ == "__main__":
    main()

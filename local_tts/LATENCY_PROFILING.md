# Local TTS latency: measurement and operation

## Preserved conditions

No model/package/driver/seed/generation-setting change. Qwen Base BF16+SDPA stays
on CUDA. No reference approval, emotion label, transcript, or consent is changed.
Every request rechecks source/candidate bytes and current review/approval/export
bindings. A request-local validation snapshot is discarded after selection; no
mtime-only or cross-request validation cache is used. Prompt tensors remain a
separate RAM-only LRU4 cache, keyed by reference bytes AND exact transcript.

## Preload

In SONGI: Research → 로컬 음성 관리 → **Local preload · 사전 준비**.
It explicitly prepares the currently approved default reference/model/prompt,
without target text, RNG advance, or WAV synthesis. It is not run on import or
default Gemini mode, avoiding unexpected GPU occupation. Its cost is displayed
separately, never subtracted from Cold results. First synthesis CUDA kernels may
still be cold. Cache clear and model unload remain explicit, busy-guarded actions.

## Reproduction (operator only; don't run GPU workers simultaneously)

From the project root in PowerShell; use existing installed environments:

```powershell
# Numeric-only bank profiler; no model/GPU/speech/API call.
.\.venv311\Scripts\python.exe -m evaluation.local_latency bank-profile --recording <recording_UUID>
# One genuine Cold + five genuine Warm syntheses, same previous public chat text.
.\.venv311\Scripts\python.exe -m evaluation.local_latency synthesis-benchmark --recording <recording_UUID>
# Separate process: preload A; synthesize A,A,B,A; all references already approved.
.\.venv-zstts\Scripts\python.exe -m evaluation.local_latency cache-switch --recording <recording_UUID>
# Summarize only exact public operator fixture turns, not users' conversations.
.\.venv311\Scripts\python.exe -m evaluation.local_latency app-stats
```

The benchmark does NOT shorten the original 7.04-second response to meet a target.
Fixed/Emotion requests alternate but currently choose the same default; this is
a fallback/cache control, not an emotion-conditioned speech-effect experiment.
The alternate-reference test tests caching, not emotional labels or voice quality.

WAV and full benchmark records stay in the sibling private workspace under
`processed/latency/<UUID>/`; source hashes identify the code used for each run.
Older benchmark JSON uses `process_to_first_wav_s` for the span beginning after
broker setup; it is NOT OS-process creation latency. New runs use the accurate
name `benchmark_start_to_first_wav_s`. Historical records are not rewritten.
Raw audio, transcripts and prompt tensors never appear in console output.
The last switch-test request includes cProfile instrumentation and is not a
latency-baseline sample; its op totals include profiler overhead and CPU launch
cost, not isolated CUDA-kernel measurements. Synthetic regression tests ran
concurrently with that diagnostic; do not compare its timing to idle benchmarks.

## Metric definitions

- `llm_latency_ms`: Gemini inference; persona/context construction is outside it.
- `bank_build_s`: first-worker bank analysis, not repeated on Warm requests.
- `reference_selection_s`: current eligible-bank lookup, ranking and final fresh gate.
- `reference_validation_before_s/after_s`: canonical approval/consent/byte checks.
- `backend_initialization_s`: heavy Python model-library import/backend setup.
- `model_load_s`, `prompt_build_s`: CUDA synchronized; zero when reused.
- `worker_initialization_s`: historical one-time store-construction observation
  repeated for context in each result, NOT a new Warm cost; don't add it each time.
- `synthesis_s`: CUDA-synchronized complete waveform synthesis, not first chunk.
- `rtf`: synthesis/audio duration; excludes loading/prompt/verification/save/UI.
- `wav_save_s`: exclusive PCM16 WAV write and header verification.
- `gradio_wav_validate_copy_ms`: app validation + UUID copy into private upload cache.
- Provider pipeline includes worker startup/bank/validation/synthesis/result spool;
  excludes LLM and browser. The old 63.45-second app E2E is not this metric.
- Legacy server `end_to_end_latency_ms`: handler start → audio readiness, before
  research-record persistence; final-yield/debug timing includes persistence.
  Stored records stop before their own write; never add overlapping totals.
- Browser E2E: input Enter → unmuted `HTMLMediaElement.playing`. This includes
  delivery, Gradio internal postprocessing/cache, fetch/decode and browser scheduling.
  The internal Gradio cache cost is NOT separately isolated by the app copy timer.
  Physical acoustic output from a loudspeaker/microphone was not measured.
- DOM/image display observations use a polling readiness check + double rAF;
  they are observations/upper bounds, not a hardware paint measurement. Background
  scheduling can delay the probe. Playback event timing does not use polling.

[browser_latency.js](../evaluation/browser_latency.js) is a disposable owned-session
probe. It stores only numbers/enums, no texts, media URLs, audio or credentials;
`window.__songiProbe.dispose()` restores instrumentation. Only public operator
inputs may be used in agent-controlled browser checks. Real review/comparison
reference UIs remain user-only.

## Limits and next decisions

Warm E2E <=10s remains unmet on the measured 3060 Ti with unchanged quality settings.
Do not reduce max tokens, truncate dialogue/audio, alter voice, or call loading
preparation a zero-cost operation to make the target appear met. The remaining
bottleneck is autoregressive synthesis; optimized kernel/streaming approaches
need a separate compatibility and same-quality validation, not an untested toggle.
No new model installation or hardware change is part of this work.

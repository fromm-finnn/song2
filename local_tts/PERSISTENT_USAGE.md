# Phase 4.6-A.2 · Private reference and persistent inference

> Historical staged validation guide. The current integrated SONG2 prototype is described
> in the [public summary](../PUBLIC_PROJECT_SUMMARY.md). Old stage-specific statements
> and timings below are not claims that later integration is absent. Private raw
> measurements and standalone reference/generated audio are intentionally excluded.


Only the independent `.venv-zstts` environment is used. The model, package pins, old feasibility scripts/results and working Gemini app are unchanged. No ASR, SER, diarization, reference bank, emotion instructions, new model downloads, network listener or Gradio integration is implemented.

## 1. Prepare an authorized reference yourself — do not send it to the agent

Keep the voice, its exact transcript/config and generated personal-voice audio **outside the Git project** in an owner-controlled local folder. Do not attach them, paste them in chat, ask the agent to inspect the folder or run the private job through an agent terminal. Git ignore is not access control or encryption. Prefer a local nonsynced folder; avoid OneDrive/network/cloud-backed folders, public logs and crash dumps.

Start with one clean mono WAV, roughly 3–10s; the guard permits 1–30s and 8–96kHz, at most 20MiB. No background music, other speakers, overlaps or private content. Provide the **exact** words actually spoken; no automatic transcription/correction is performed. Stereo is rejected, not silently downmixed. The original is read only, never overwritten.

In a terminal YOU operate, copy [session.example.json](./session.example.json) into that private folder under a name such as `session.private.json`. For example (replace the destination with your chosen folder):

```powershell
# Run from project root. Create the destination yourself first.
Copy-Item -LiteralPath '.\local_tts\session.example.json' -Destination 'C:\SONGI-private\session.private.json'
```

Edit the copied file locally in VS Code, not in chat:

| Setting | Meaning |
| --- | --- |
| `reference_audio_path` | Local WAV/FLAC path; relative paths resolve against the config folder |
| `reference_transcript` | Exact reference words; private, never echoed or recorded in metrics |
| `target_texts` | Four supplied Korean quality-check lines by default; editable locally |
| `language` | `Korean` initially; explicit supported language, no silent auto-switch |
| `output_path` | Private output folder; relative to config; each session creates a new random subfolder |
| `seed` | 20261205 initially; same seed reset for controlled repeats |
| `benchmark_repeats` | 2–10, default 3; same first target repeated, not all four |
| `consent` | Speaker AND rights-holder permission, cloning and local processing authorization, user review and local-research scope |

All consent booleans default to **false**. Set them to true only AFTER confirming the corresponding permission. `evidence_note` records the local basis; never paste it into chat. Permission to record/analyze is not necessarily permission to clone; publication is a separate approval and this tool publishes nothing. The software validates the user's declarations but cannot verify legal rights, speaker identity, voluntariness or the reference/target transcript's truth.

URLs/UNC paths are rejected. Human voice/config/output paths inside the Git project are rejected even when ignored. Mapped network drives and OS sync software cannot be reliably identified by the script; choose genuine local storage yourself. The agent has not opened any personal voice/config and will not do so by default.

## 2. Run in your own terminal

Run these commands **from the project root** with the existing dedicated environment. Do not install or upgrade packages.

```powershell
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --config 'C:\SONGI-private\session.private.json'
```

Interactive commands are numbers only:

| Command | Action |
| --- | --- |
| `1` then Enter | Generate the four configured quality-check lines in the same model session |
| `2` | Repeat the first target with fixed reference/language/seed/settings for timing |
| `3` | Reload local config validation and invalidate only the reference prompt; next generation builds the new prompt |
| `4` | Clear the in-memory prompt, preserving the model |
| `5` | Unload prompt/model and ask PyTorch to release cache; a later explicit generation reloads |
| `0` | Exit worker and release its process/CUDA context |

You can edit reference path/transcript/consent in the private config while the session is waiting. The next request re-reads it and verifies consent and current file bytes, rebuilding only the prompt when needed. The output root is fixed for a session; changing it requires restart. Do not edit files while they are being read/generated. Revocation prevents **new** requests and clears the prompt; it cannot recall a synthesis already in flight. Never delete consent records to hide unauthorized use.

Noninteractive alternatives (still run locally yourself):

```powershell
# Four targets: one model/prompt, sequential generation.
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --config 'C:\SONGI-private\session.private.json' --mode batch
# First target only, repeated 3 times with identical seed/settings.
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --config 'C:\SONGI-private\session.private.json' --mode benchmark
```

Open your configured output folder in Explorer. Each session has an anonymous 32-character folder ID containing UUID-named PCM16 WAVs plus `metrics.json`/`metrics.csv`. The JSON records `target_slot` (0–3 for the four target list), creation order and WAV filename so you can match the local lines without writing their text into logs. Console output intentionally does **not** print absolute output/reference/config paths or text. Do not upload generated personal-voice WAVs or the private config automatically.

Four initial target lines are the greeting, congratulation, worried response and shy response specified in the task. These are **content examples for listening**, not evidence that Base obeys emotion instructions. Listen for pronunciation, omissions/repetitions, transcript fidelity, naturalness and perceived timbre resemblance. Store listening notes only in your private folder, optionally keyed by `target_slot` and WAV UUID. Worker quality/listening fields remain null until human review; no automatic quality/emotion/speaker scores are produced.

## 3. Persistence, privacy and limits

[persistent.py](./persistent.py) holds one CUDA model and **at most one prompt**. It uses the official [`create_voice_clone_prompt` / `voice_clone_prompt` API](https://github.com/QwenLM/Qwen3-TTS#voice-clone), not patched model internals. The cache key is a per-process-secret HMAC over length-delimited audio bytes and exact transcript; the key, audio hash, transcript, reference path, prompt and embedding are never logged/exported. Input bytes and consent are checked again even on cache hits. Changing audio bytes or transcript refreshes the prompt; changing target text does not. Cache is RAM-only and gone on process exit; there is no pickle, `.pt` embedding file, cross-process prompt persistence or reference bank.

The parent launcher measures process launch to first closed/validated WAV using a small local stdout readiness event. That pipe carries anonymous numeric status only, **not audio, transcripts or embeddings**. The worker reads the private config/voice directly from local storage. Output is filtered through a strict field/code allowlist, third-party Python/native diagnostic output is suppressed, and raw exceptions/tracebacks are not stored. Launch **only** through `local_tts.launch_session`; the child module is an internal implementation detail.

HF/Transformers offline and telemetry-off settings apply only to the worker; a Python audit hook blocks network connects/DNS/sendto. There are no external API calls, cloud endpoints, external ASR or model downloads in this path. These are defense-in-depth controls for this reviewed program, **not an OS-level sandbox or protection from malicious native dependencies, OS sync, screen recording, paging or crash-dump software**. The program does not encrypt files or promise forensic memory erasure.

Clear/unload drops Python/Torch references, runs GC/synchronize and empty_cache. CUDA libraries/allocator may retain some memory until process exit. In the actual run, explicit unload left 8.125MiB allocated / 318MiB reserved; do not call that zero or proof of secure wiping. Exit (`0`) ends the whole inference process. Existing WAVs/private source files are preserved, not deleted by clear/unload; delete derived private outputs yourself when needed. Do not ask an agent to browse private data to confirm deletion.

## 4. Timing definitions and measured synthetic run

The agent ran only the already authorized synthetic formant fixture, **not personal voice**:

```powershell
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --synthetic --mode benchmark
```

Run `389ef0dc80274096904b6c254a9ed642`: JSON (local-only artifact; excluded from this release) / CSV (local-only artifact; excluded from this release).

Model/prompt constructed **once each**. Model load 2.2559s, prompt construction 1.9988s. Parent-observed process-to-first-WAV **17.1943s**; worker script-entry-to-first-WAV 17.0858s. The parent starts its monotonic timer immediately before Popen; the endpoint is reception of a ready event emitted after WAV close/validation, so pipe scheduling overhead is included, playback is excluded. This is not cold filesystem/cache timing.

| Request | Prompt hit | Synthesis | WAV duration | RTF | Request total |
| --- | --- | ---: | ---: | ---: | ---: |
| First | false | 3.9429s | 2.16s | 1.8254 | 16.9695s |
| Warm 1 | true | 3.9433s | 2.16s | 1.8256 | 4.2473s |
| Warm 2 | true | 3.8873s | 2.16s | 1.7997 | 4.2064s |

Same synthetic reference, exact same target, Korean, seed 20261205, `do_sample=true`, `max_new_tokens=512`, same existing model defaults, BF16/SDPA/cuda:0. Seed control is not a guarantee of bitwise determinism on all hardware. Output mono PCM16, 24000Hz, valid finite/non-silent waveforms. Synthesis uses CUDA-synchronized boundaries including codec decode/returned waveform; excludes model load, prompt preprocessing and WAV IO. Request total also includes validation/file hashing/GC/IO. Metrics contain no input text; the synthetic benchmark's fixed text is known from code.

Peak synthesis allocated **2294.1064MiB**, reserved **2352MiB**. After each generation and GC, allocated **2112.7988MiB** for all 3 requests: observed change **0MiB**. Reserved stayed 2352MiB. This short sample does not prove absence of long-running leaks or behavior under reference changes/concurrency. CUDA stays single-job; all parameters must remain `cuda:0`, no CPU offload/fallback. Errors are codes, no automatic retry or different model.

The old feasibility run used varying seed/target lengths, its prompt setup was 15.8707s and synthesis RTF 2.07–2.27; it did not record full process-to-first-WAV. This run's input control, initialization/timing scope and pre-existing caches differ. **Do not attribute the numeric difference to persistence alone**, claim prompt setup is always 2s or infer real-person voice quality. Persistence is directly evidenced by load/build counters and cache hits. RTF is still >1: real-time non-streaming synthesis remains unachieved.

## 5. Regressions and still unverified

Offline lifecycle/privacy tests use fabricated bytes, not voice samples. Tests cover consent-before-read/revocation, content/transcript invalidation, one model/prompt, release/reload, unchanged original, error/output redaction, fixed seed, network block, interactive menu and private CLI-error filtering. Model-prompt switching is unit-tested; the actual GPU benchmark uses one fixed reference. No personal voice has been opened, cloned, listened to or scored. Four-line human listening quality, long-run memory stability and live app integration are pending.

The original [smoke_test.py](./smoke_test.py) remains a **synthetic-only historical tool**, including its older verbose reports. Do not adapt it by removing its human-reference guard. Use the new private launcher for authorized real voices. Test commands:

```powershell
.\.venv-zstts\Scripts\python.exe -m unittest local_tts.test_persistent local_tts.test_smoke -v
.\.venv311\Scripts\python.exe -m pytest -q tests
```

Next provider design is documented separately in [LOCAL_PROVIDER_DESIGN.md](./LOCAL_PROVIDER_DESIGN.md). It is not an installed app adapter or running localhost service.

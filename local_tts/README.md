# SONG2 · Independent Local Zero-shot TTS Feasibility

> Historical staged validation guide. The current integrated SONG2 prototype is described
> in the [public summary](../PUBLIC_PROJECT_SUMMARY.md). Old stage-specific statements
> and timings below are not claims that later integration is absent. Private raw
> measurements and standalone reference/generated audio are intentionally excluded.


**Phase 4.6-B:** [Offline Voice Preparation Guide](../voiceprep/RUN_PIPELINE.md) implements independent diarization, candidate extraction, Korean ASR, private review and approved Qwen-config export. Two models and CUDA/CPU inference were validated with owned synthetic data, NOT personal calls or human listening. [Preflight](./VOICE_PREPARATION.md) remains historical. Do not run this legacy synthetic smoke script on call recordings.

**Phase 4.6-A.2 update:** authorized human-reference input and a private persistent worker are now available through [PERSISTENT_USAGE.md](./PERSISTENT_USAGE.md). The old smoke-test flow below remains synthetic-only and its results are preserved. Use the new launcher, not this legacy script, for personal voice. No app integration or package/model upgrade has been performed.

Phase 4.6-A only. This CLI does **not** import or integrate the SONGI app, read `.env`, call Gemini, train a model, implement emotion instructions, or silently fall back to CPU. Keep the app in `.venv311`; run this experiment in `.venv-zstts`.

## Verified configuration

Windows 11, Python 3.11.7, RTX 3060 Ti 8GB / compute capability 8.6, driver 610.88. PyTorch 2.8.0+cu128 / TorchAudio 2.8.0+cu128, qwen-tts 0.1.1, Transformers 4.57.3, Accelerate 1.12.0. All model parameters were verified on `cuda:0`, dtype BF16, Transformers attention configuration SDPA. This does not identify which internal CUDA SDPA kernel PyTorch selected. No external FlashAttention package, system CUDA update, driver update or additional large model was installed. The unrelated existing nvcc 11.1 remains unchanged.

Full installed versions: [requirements-lock.txt](./requirements-lock.txt). This includes a separate Gradio 6.17.3 pulled by Qwen; the working app's Gradio 5.50.0 is unchanged. The lock is a tested version snapshot, not a security audit or hashes-based supply-chain lock.

Model: [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), Apache-2.0 model card, snapshot `5d83992436eae1d760afd27aff78a71d676296fc`. The complete snapshot contains its speech tokenizer. Downloaded 13 files / 2,516,106,051 bytes; size checks passed and both large weight files matched HF LFS SHA-256. No separate tokenizer model download is needed.

## Reproduce (PowerShell from project root)

These commands download/install software when missing. The original task's user approved these operations. Future operators must have disk/network permission and review references before cloning. At least 30GiB free is a conservative preflight budget; do not install into the application venv.

```powershell
# Only if the isolated environment does not already exist:
.\.venv311\Scripts\python.exe -m venv .venv-zstts
.\.venv-zstts\Scripts\python.exe -m pip install --no-cache-dir torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv-zstts\Scripts\python.exe -m pip install --no-cache-dir -r local_tts/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv-zstts\Scripts\python.exe -m pip check

# This script downloads ONLY the pinned approved Qwen snapshot (~2.52GB).
.\.venv-zstts\Scripts\python.exe local_tts/download_model.py

# Download official eSpeak NG 1.52 MSI (~12.8MB), read-only extract it,
# then synthesize a new formant reference through the synchronous DLL API.
# Does NOT install MSI, register SAPI or change global PATH.
.\.venv-zstts\Scripts\python.exe local_tts/prepare_reference.py --create

# Offline CUDA math check; then optional model-load-only check:
.\.venv-zstts\Scripts\python.exe local_tts/smoke_test.py --probe
.\.venv-zstts\Scripts\python.exe local_tts/smoke_test.py --load-only

# Default: first greeting, warm greeting repeat, warm congratulation.
# 3 local syntheses, no API requests; new timestamped output directory each run.
.\.venv-zstts\Scripts\python.exe -u local_tts/smoke_test.py

# Pure stdlib offline tests, no model/GPU/network:
.\.venv-zstts\Scripts\python.exe -m unittest local_tts.test_smoke -v
# Existing app tests in the ORIGINAL environment:
.\.venv311\Scripts\python.exe -m pytest -q tests
```

All paths are resolved from the scripts, not shell cwd. Download caches, tool extraction, model snapshots, reference audio/transcript/permission metadata, generated WAV and measurements stay local and Git-ignored. The helper may use OS temporary files during normal package installation; no system tool is registered. Do not publish ignored artifacts automatically. Downloads use the official package/model/tool origins; no user credentials are needed. Inference sets HF/Transformers offline and telemetry-off flags before imports.

## Synthetic reference and permission basis

Reference: built-in Korean eSpeak NG **formant** voice, not a recording or a learned imitation of a particular person, with the original transcript:

> 오늘은 조용한 방에서 책을 읽고 음악을 들었어.

Created locally, mono PCM16 / 22050Hz / 3.982630s. No MBROLA voice, public human sample, Gemini preview, private voice or call recording is used. WAV SHA-256: `eecf775fc44d2b0ea35349a97551136437d033f12203056f10ad0d3c62d575db`.

Sources: [official formant-synthesis description](https://github.com/espeak-ng/espeak-ng/tree/1.52.0), [GPLv3 source license](https://github.com/espeak-ng/espeak-ng/blob/1.52.0/COPYING), [GNU output-license explanation](https://www.gnu.org/licenses/gpl-faq.html#GPLOutput). GPLv3 permits running the program; output from original input is not automatically covered by the program's copyright. This reference is newly generated formant output from project-authored text, not copied speech content or a human identity. This is the documented basis for local cloning/resynthesis of this synthetic test asset, not a blanket authorization to clone third-party voices. Binary redistribution/publication is outside this task and needs its own license/notice review.

Generated `references/synthetic_ko.json` records source, exact transcript, engine version/MSI hash, WAV hash, permission rationale and sources, and `publication_approved=false`. The smoke script requires those permission fields and a matching audio hash; this metadata check is not an automated legal assessment. It currently rejects human references intentionally. A future explicitly authorized human-reference workflow must be reviewed separately rather than bypassing that guard.

The extracted official CLI exits with `0xC0000005` on this machine even for `--version`; the root cause is unknown. The same DLL's version/initialization and synchronous Korean synthesis work. We therefore use its official C API with callbacks and a process-local relative data path; no replacement binary/global install was needed. Do not describe this as a proven Unicode-path fix.

## Actual run: 20261205_180308_15160519

JSON measurements (local-only artifact; excluded from this release) / CSV (local-only artifact; excluded from this release).

| Run | Target | Synthesis wall time | Output duration | RTF |
| --- | --- | ---: | ---: | ---: |
| First | 안녕, 오늘 하루는 어떻게 보냈어? | 4.6140s | 2.16s | 2.1361 |
| Warm repeat | Same greeting, different fixed seed | 5.6409s | 2.72s | 2.0739 |
| Warm second text | 정말? 너무 잘됐다! 축하해. | 5.8051s | 2.56s | 2.2676 |

Model load 2.9508s; first reference-prompt construction 15.8707s, reused by all 3 syntheses. First generation including reference construction is 20.4847s, excluding model load/imports/WAV IO. Model load + prompt + first synthesis is 23.4355s, a sum of measured stages, **not full process-to-first-audio latency**. The run's 44.7310s process elapsed covers all 3 outputs. The initial script did not record first-WAV elapsed separately; later executions also record `first_wav_elapsed_s`. There was a preceding load-only check (2.8021s), so no OS cold-cache claim is made.

Peak PyTorch allocated across load/prompt/inferences: **2311.5161MiB**; peak reserved: **2412MiB**. Sampled total-device peak: **4994MiB**, including desktop/other processes/CUDA overhead, **not this process's allocation**. Sampling runs approximately every 250ms plus subprocess overhead and can miss brief peaks. PyTorch allocated/reserved are recorded per stage with explicit reset boundaries. No OOM/CUDA error was observed in the actual Qwen run.

All 3 outputs: mono PCM16 WAV, **24000Hz**, nonempty/non-silent finite waveform, saved header/frame count validated. Output peak absolute amplitudes: 0.5625 / 0.7890625 / 0.84765625. These are numerical validity checks, not naturalness or Korean intelligibility scores.

CUDA is synchronized at timing boundaries. Synthesis timing includes autoregressive generation, codec decode and returned waveform, excludes reference prompt construction and WAV saving. RTF = this synthesis time / actual output duration; WAV IO was ~0.004s separately. BF16 math probe occurs before model loading but there is no hidden speech-generation warmup. Seeds vary deterministically by run index; stochastic output durations differ. With only 3 outputs these are observed examples, not a robust latency distribution or proof that warm generation is faster.

**Decision:** the approved Base checkpoint can load and produce valid Korean-requested WAVs on this 8GB Windows CUDA GPU without CPU offload. RTF is greater than 2 in this run, so real-time non-streaming synthesis is **not achieved**. First prompt preprocessing is substantial. Human Korean listening/transcript fidelity, naturalness and voice identity are **not evaluated**. A robotic reference cannot establish natural human-voice cloning quality. The Base has no validated direct emotion instruction control; no emotion score or transfer claim is made.

## Listen locally

Open these WAV files with a local audio player:

- Reference (local-only artifact; excluded from this release)
- First greeting (local-only artifact; excluded from this release)
- Warm greeting (local-only artifact; excluded from this release)
- Congratulation (local-only artifact; excluded from this release)

Record listening feedback separately; do not mark Korean fidelity/quality verified from file validity alone. ASR/SER/speaker models, reference bank, cloud comparisons and SONGI UI/provider integration are deliberately absent.

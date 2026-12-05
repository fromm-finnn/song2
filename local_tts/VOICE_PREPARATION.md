# Phase 4.6-B — Offline Voice Preparation

> Historical staged validation guide. The current integrated SONG2 prototype is described
> in the [public summary](../PUBLIC_PROJECT_SUMMARY.md). Old stage-specific statements
> and timings below are not claims that later integration is absent. Private raw
> measurements and standalone reference/generated audio are intentionally excluded.


**Latest update:** installation and actual synthetic-data validation are complete.
See [the implemented pipeline guide](../voiceprep/RUN_PIPELINE.md) and
[measured progress](../PUBLIC_PROJECT_SUMMARY.md). Models and CLI are available;
personal-call accuracy and human listening remain unverified. The preflight
description below is preserved as the earlier investigation/approval-gate record.

## Current status: installation approval required

2026-12-05: dependency/storage investigation completed. **The diarization, extraction,
ASR and review commands are not implemented or installed yet.** This document records
the proposed installation and privacy contract, not successful pipeline inference.
The user requested a size report and approval before large downloads. Existing
SONGI and persistent Qwen inference are unchanged. Do not process private calls with
the agent, including by inspecting their names, metadata, audio or transcripts.

## Environment and installation proposal

Use a new project-local `.venv-voiceprep` based on the existing Python 3.11.7
interpreter. Do not use `--system-site-packages`, install into `.venv311` or
`.venv-zstts`, or upgrade global Python/CUDA/drivers. Do not copy an existing venv.
Keep Qwen stopped while diarization runs; stage processes must exit before the next
heavy model starts. Do not kill unrelated processes automatically.

| Component | Proposed version / device | Evidence and remaining check |
| --- | --- | --- |
| pyannote.audio | 4.0.3 / CUDA | Official release pins torch/torchaudio 2.8.0 and torchcodec 0.7.0; compatible version selection, NOT locally tested |
| torch / torchaudio | 2.8.0+cu128 / matching versions | Official Windows CPython 3.11 wheels exist; this stack already works in the separate Qwen env, not proof for pyannote |
| torchcodec | 0.7.0 / CPU decoder wheel | Windows CPython 3.11 wheel exists; import/DLL behavior still needs verification |
| faster-whisper | 1.2.1 | Official Python >=3.9 distribution; Korean candidates only |
| CTranslate2 | 4.6.0 / CPU INT8 initially | Official Windows CPython 3.11 wheel exists; explicit CPU configuration, not automatic GPU failure fallback |
| FFmpeg / ffprobe | Existing executables | Reuse C:/ffmpeg/bin; no global install or PATH mutation |

PyPI currently reports pyannote.audio **4.2.0**, faster-whisper **1.2.1**,
CTranslate2 **4.9.2**, TorchCodec **1.0.0**. These are metadata observations,
not a recommendation to install the latest unconstrained releases. In particular,
TorchCodec versions must match PyTorch, which its wheel metadata alone does not
enforce. The older pyannote 4.0.3 release is proposed to obtain an explicit known
dependency contract on torch 2.8, not because 4.2.0 is demonstrated incompatible.
No complete transitive lock or resolver simulation has been performed yet.

Existing FFmpeg is a **static build** (2024-01-24, --enable-static), with only
ffmpeg.exe/ffprobe.exe/ffplay.exe in its bin directory. It does not provide the
shared FFmpeg DLLs required by TorchCodec file decoding. Prefer the documented
pyannote **in-memory waveform + sample_rate** input, decoded locally by FFmpeg,
rather than silently replacing system FFmpeg. pyannote's official 4.0.3 IO handles
TorchCodec import failure and documents this waveform alternative. Verify it on
synthetic data; do not suppress unexplained failures or claim TorchCodec works.
If shared FFmpeg becomes necessary, report a separately scoped portable download
and its size before adding it. No conda/WSL/system codec changes are currently proposed.

CPU INT8 ASR is intentional: only a small number of 3–10-second clips are involved.
It avoids making CTranslate2/cuDNN DLL configuration an initial blocker. GPU ASR
is a future explicit option, not silently enabled. Faster-whisper's current GPU
instructions require CUDA 12 + cuDNN 9; CTranslate2's general installation page
still mentions cuDNN 8, while its 4.5+ changelog documents the switch to cuDNN 9.
An actual GPU smoke test would be required before claiming GPU ASR compatibility.

## Download and disk budget (no large files downloaded)

Sizes below came from unauthenticated public HF/PyPI metadata and official wheel
HTTP HEAD, not inferred from parameter counts. GB = 10^9 bytes, GiB = 2^30 bytes.

| Item | Additional download |
| --- | ---: |
| Community-1 inference files: config, embedding, segmentation and two PLDA files | 32,821,421 bytes (~32.82 MB) |
| Faster-whisper-small inference files: model, config, tokenizer, vocabulary | 486,212,372 bytes (~486.21 MB) |
| torch 2.8.0+cu128 Windows cp311 wheel | 3,461,420,395 bytes (~3.46 GB) |
| matching torchaudio wheel | 4,678,509 bytes |
| TorchCodec 0.7.0 Windows cp311 wheel | 1,563,430 bytes |
| pyannote.audio 4.0.3, faster-whisper, CTranslate2, NumPy/SciPy/PyAV/ONNX Runtime and other dependencies | Exact complete resolver total pending |
| Overall network budget | **Estimated 4–6 GB**, not a measured full dependency total |
| Installed environment/models, temporary wheels and caches | Allow **25–30 GiB free**; not a guaranteed upper bound |

C: free at this preflight: **172,183,547,904 bytes = 160.36 GiB**. Sufficient for
this proposed budget; recheck immediately before installation. Existing environments
consume disk separately; do not hard-link/copy their packages to evade isolation.
No re-download of Qwen, separate speaker encoder, Whisper large or English-only
small.en model is proposed. If the resolver adds a major dependency, pause and report.

Approved model identities will be pinned before download:

- `pyannote/speaker-diarization-community-1`: observed revision
  `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`, CC-BY-4.0.
- `Systran/faster-whisper-small`: observed revision
  `536b0662742c02347bc0e980a01041f333bce120`, multilingual, Korean supported by
  the original Whisper-small. Preserve conversion and upstream license notices.

## User preparation: gating and credentials

1. Open the official [Community-1 model page](https://huggingface.co/pyannote/speaker-diarization-community-1)
   in your own browser, log in and review/accept its access conditions yourself.
   This includes sharing HF account information with the model owner; it is not
   permission to upload private calls, and is not voice cloning consent.
2. Create a least-privilege download/read token with access to this gated repo at
   [HF token settings](https://huggingface.co/settings/tokens). A fine-grained token
   may require the gated-model read permission. No upload/write access is needed
   for a download-only implementation; do not use the model card's git-write example.
3. Enter the token only via the future local download helper's masked prompt or a
   local ignored credential file. Do not paste it into chat, command arguments,
   project documentation or the SONGI app's existing configuration.
4. Model download happens without private data. Processing loads local snapshots
   only, without a token, offline; absent weights must fail rather than download.

The token helper is **not implemented yet**. Do not run an invented CLI command.
Do not inspect existing HF credentials to bypass the user's consent step.

## Planned private workspace and stage contract

The default workspace is the **sibling** of character-voice-agent, not inside its
Git project. Only the user-operated configuration resolves this path; the agent
has not listed or created it. If the parent directory is ever a separate Git repo,
exclude the whole private workspace there too before use. Git ignore is not an
access control or encryption mechanism.

```text
SONGI_PRIVATE_VOICE/
  raw/calls/                  # immutable originals, never overwritten/deleted
  processed/diarization/      # per-recording anonymous IDs and timestamps
  processed/segments/         # candidates and representative samples
  processed/transcripts/     # private ASR and manually corrected text
  references/                # approved audio/transcript + session.private.json
  metadata/                  # consent, inspection, review decisions and timings
```

1. **Consent and inspect.** Validate separate analysis/local-processing permission
   for all recorded parties before ffprobe/decoding. Store source mapping privately;
   only counts/durations/timings/fixed codes reach stdout. Accept local regular
   M4A/WAV/MP3/FLAC, reject URLs/UNC and network protocols/playlists. Invoke FFmpeg
   without shell interpolation, forbid overwrite, strip inherited media tags from
   derived samples, suppress stderr (it can contain paths/metadata), constrain
   protocol access and output paths, and preserve originals.
2. **Channels and diarization.** Record original rate/channels/codec/duration in
   private metadata. Two channels do not prove two isolated speakers: offer channel
   samples and require human confirmation. Otherwise analyze a 16kHz mono copy
   using Community-1 with num_speakers=2; never overwrite the original. Save ordinary
   overlapping diarization; exclusive diarization alone cannot detect overlap.
   No source separation claim: overlapping regions are excluded, not repaired.
3. **Speaker review.** Provide anonymized representative clips per recording.
   User listens locally and selects the target ID for that recording. SPEAKER_00
   is not a person's identity; IDs cannot be reused across recordings automatically.
4. **Candidate extraction.** Use continuous non-overlapping turns (3–10s initially),
   retain safe boundary padding without adjacent speakers and rank a bounded number
   of clean candidates. Do not concatenate unrelated turns or arbitrarily slice a
   long sentence into the reference length. Preserve source rate in reference WAVs
   where compatible; resample only analysis copies. Exclude contaminated segments.
5. **Candidate-only ASR.** Exit diarization process, then run the multilingual small
   model on selected-speaker filtered candidates with language=ko, task=transcribe,
   local_files_only. No full-call transcript. ASR confidence/no-speech probabilities
   are model outputs, not proof of exact text or privacy safety.
6. **Local review.** Prefer a minimal user-operated CLI with private review JSON
   edited in the user's editor and local playback; no transcript printed to logs.
   Confirm listening, exact corrected transcript, single speaker, sentence boundary,
   absence of private content and approval/rejection. No LLM-based transcript cleanup.
7. **Export.** Only explicitly approved, unchanged audio and transcript plus confirmed
   cloning rights can produce a ready reference/session config. Revoke approval if
   content/transcript/target speaker/consent changes. Export private copies under
   UUID names, preserve source lineage privately, never auto-start TTS.

Initial configurable indicators should include actual duration, sample peak,
clipped-sample fraction (with documented threshold), RMS dBFS, silence-frame fraction
and diarization overlap intersection. Any noise/ranking proxy is a **heuristic**, not
measured SNR, speaker purity, naturalness or word completeness. Listening remains
mandatory; telephone bandwidth and diarization/ASR errors cannot be repaired by
resampling. Aggressive denoising is not proposed.

Network controls must be active **before library imports**: HF offline and telemetry
off, PYANNOTE_METRICS_ENABLED=0, OpenTelemetry disabled, Python outbound connection/DNS
guard, no hosted API providers, and FFmpeg local-protocol-only input. Test denial
explicitly. These measures are not an OS firewall or a guarantee against native
dependency exfiltration. For stronger isolation the user may run processing with
the network disconnected; do not change system firewall rules without permission.
Whisper tokenizers/VAD assets must be predownloaded or packaged; missing files must
not trigger a network fallback. No private speaker embeddings written to disk by default.

## Existing Qwen session compatibility

Preserve [session.example.json](./session.example.json),
[load_config](./persistent.py) and [launch_session](./launch_session.py).
The exporter must populate the existing keys, not invent another inference API:

- reference_audio_path: approved mono WAV/FLAC outside the project, relative to config;
- reference_transcript: exact human-corrected spoken words, never ASR-only approval;
- language: Korean; output_path: private directory outside the project;
- target_texts, seed and benchmark_repeats: existing contract;
- consent: all five existing flags explicitly verified, scope=local_research,
  nonempty private evidence_note, publication_allowed=false unless separately authorized.

Analysis permission must not automatically become cloning permission. Export should
refuse missing/revoked permissions or unreviewed candidates. Validate compatibility
with fabricated data through the existing config loader in the Qwen environment.
After implementation/approval, the **user** can run their own exported private config:

```powershell
# From character-voice-agent; substitute your own approved private config locally.
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --config '..\SONGI_PRIVATE_VOICE\references\session.private.json'
```

This existing command is available now; the Phase B exporter and config shown by
this path do not exist yet. Never provide private config contents to the agent.

## Verification and next approval

Preflight checks actually performed: existing app **93 tests passed**; local TTS
**26 tests passed**; app pip check passed; localhost /config checked separately.
No diarization inference, ASR, private recordings, new GPU quality/latency measurements,
or pipeline approval/export test has been performed. No Gemini API calls or model
downloads occurred. Synthetic tests are not evidence of real telephone accuracy.

After installation approval and HF gating preparation:

1. Recheck space; resolve/pin wheels in the new environment, stop on unexpected
   source builds/large additions; capture pip check and actual lock.
2. Download the two pinned snapshots only; verify file sizes/hashes and offline load.
3. Implement staged processing/review/export with privacy/failure-path tests.
4. Build a two-formant-voice fixture with owned text using the existing eSpeak NG
   DLL (no human recordings): mono/stereo/overlap/silence/clipping variants and known
   timeline. Record generation parameters/rights basis. Synthetic ASR/diarization may
   perform poorly; report failures honestly instead of passing known ground truth
   into the model. No claim that artificial voices predict real-call performance.
5. Test all four container formats, overlap exclusion, recording-local speaker IDs,
   missing/revoked consent, missing model/network denial, immutable originals,
   manual transcript edits/privacy rejection, approval invalidation and Qwen config
   compatibility. Record actual statistics, model timings and unverified items.
6. Rerun app/local TTS regressions. Human private-call processing remains exclusively
   user-operated, and is not needed for the agent's synthetic validation.

## Official sources inspected

- [Community-1 model card, gated terms, offline/tensor/overlap interfaces](https://huggingface.co/pyannote/speaker-diarization-community-1)
- [Community-1 public file-size/revision metadata](https://huggingface.co/api/models/pyannote/speaker-diarization-community-1?blobs=true)
- [pyannote 4.0.3 pinned release dependencies](https://pypi.org/pypi/pyannote.audio/4.0.3/json)
- [pyannote 4.0.3 waveform IO alternative](https://github.com/pyannote/pyannote-audio/blob/4.0.3/src/pyannote/audio/core/io.py)
- [TorchCodec compatibility/shared FFmpeg requirements](https://github.com/meta-pytorch/torchcodec#installing-torchcodec)
- [TorchCodec 0.7.0 Windows wheel metadata](https://pypi.org/pypi/torchcodec/0.7.0/json)
- [Faster-whisper requirements and CPU/GPU execution](https://github.com/SYSTRAN/faster-whisper)
- [Faster-whisper-small model metadata](https://huggingface.co/api/models/Systran/faster-whisper-small?blobs=true)
- [Original multilingual Whisper-small (Korean listed)](https://huggingface.co/openai/whisper-small)
- [CTranslate2 Windows wheel requirements](https://opennmt.net/CTranslate2/installation.html)
- [CTranslate2 4.6.0 changelog including cuDNN9 transition](https://github.com/OpenNMT/CTranslate2/blob/v4.6.0/CHANGELOG.md)
- [pyannote telemetry controls](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/telemetry/metrics.py)

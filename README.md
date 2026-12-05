# SONG2

### Personalized Multimodal Character AI

An end-to-end Korean character-chat research prototype: consented voice data →
reviewed references → personalized speech → multimodal conversation.
Character: **송이** (Songi), a fictional 26-year-old friend.

**Status: Work in Progress.** An independent personal research and development project.
The website is a static presentation with prerecorded demonstrations, not a hosted inference service.

<!-- PUBLIC_RELEASE_LINKS -->

[Project page](https://fromm-finnn.github.io/song2/) ·
[Main demo](https://fromm-finnn.github.io/song2/videos/SONG2_Main_Demo_Final.mp4) ·
[Source repository](https://github.com/fromm-finnn/song2)

Project-authored code is [MIT licensed](LICENSE), copyright 2026 Dongchan Kim.
Character artwork, screenshots, video/audio and third-party materials are
[excluded from that code license](LICENSE_SCOPE.md).

![SONG2 — authored Mock conversation](portfolio_release/screenshots/conversation.png)

*Illustrative Mock conversation with non-speech test tones, not a private transcript
or voice-quality sample. The website's four prerecorded videos separately show
actual inference and authorized speech excerpts; edited waits are identified.*

## 1. Introduction

SONG2 explores how persona, conversation context and character emotion can coordinate
dialogue, illustration and personalized speech on a consumer GPU. It integrates
pretrained models/services; **no new foundation model was trained or fine-tuned**.
Emotion inference/reference selection are components, not the project's entire identity.

The contribution is an independent research-engineering integration: bounded dialogue
context, consent-aware audio preparation, personalized synthesis, controlled evaluation
and service prototyping—not new model training or an autonomous agent.
[Engineering evidence](docs/evidence/ENGINEERING_CASE_STUDIES.md).

Research hypothesis: emotion-matched references improve expressiveness while preserving
speaker identity. **The present reference dataset does not establish that effect.**

## 2. Features

- Persona-driven Korean chat, bounded session context, Pydantic structured output.
- Six original visual states: neutral, happy, shy, angry, worried, surprised.
- Gemini TTS / Local Fixed / Local Emotion-Aware modes.
- Offline diarization, overlap exclusion, quality screening, candidate-only Korean ASR.
- Human transcript correction, explicit approval and approval-bound reference export.
- Persistent GPU worker, RAM prompt cache, staged text/image before speech.
- Per-message replay, autoplay, stale-result suppression, separate Voice/Research tools.

## 3. System Architecture

```mermaid
flowchart TD
    A[Authorized recording / local only] --> B[Inspect / diarize / human speaker selection]
    B --> C[Exclude overlap / quality-filter segments]
    C --> D[Candidate-only Korean ASR]
    D --> E[Human listen / correct / approve]
    E --> R[Private approved Reference Bank]
    U[User message] --> H[Persona + bounded context]
    H --> L[Gemini LLM]
    L --> J[Validated dialogue / emotion / intensity / style]
    J --> T[Text first]
    J --> I[Original image selection]
    J --> S[Fixed / emotion-aware reference selection]
    R --> S
    S --> W[Persistent Qwen worker + prompt cache]
    J --> G[Optional Gemini TTS]
    W --> P[Controlled WAV handoff / message playback]
    G --> P
```

Private reference audio/transcripts never enter LLM context. **Live chat text,
persona and conversational context are sent to Gemini**; Mock mode sends neither.

## 4. Character Chat

송이 speaks informal Korean as an adult friend. Fictional background, interests,
language habits and emotional reactions are editable in
[profile.json](characters/original/profile.json) and
[system_prompt.txt](characters/original/system_prompt.txt).

Context separates Persona, Relationship, Situation, Recent History, User Information
and Previous Emotion. Default memory: **20 messages / 10 exchanges** per session.
The 8,000 estimated-input-token budget uses a UTF-8 heuristic, not an exact provider
tokenizer. Old complete exchanges are dropped first; no long-term DB/RAG is implemented.

```json
{
  "dialogue": "정말? 너무 잘됐다! 그동안 열심히 준비했잖아.",
  "emotion": "happy",
  "intensity": 0.85,
  "voice_style": "warm, cheerful, excited"
}
```

Emotion describes the character's contextual reaction, not just the user's mood.
Live validation/API failures are explicit errors, not silent Mock/model fallbacks.
The white UI provides readable bubbles, original image proportions, independent
history scrolling, Enter/Shift+Enter, reset confirmation and compact real-progress
audio. Displayed dialogue and synthesized dialogue match.

## 5. Voice Reference Construction

Local tools inspect M4A/WAV/MP3/FLAC. Community-1 estimates turns on a separate
16 kHz mono waveform; reference extraction preserves native quality. A person selects
the target per recording: speaker IDs are not persistent identities. Overlap is
excluded, not claimed to be cleanly source-separated.

Configurable 3–10 s continuous candidates are checked for clipping, silence and level;
noise/ranking features remain heuristics, not SNR, identity or perceptual-quality scores.
Faster-Whisper transcribes candidates only. Humans listen, correct transcripts,
verify completeness/privacy and explicitly approve; automatic quality pass is not approval.

Observed funnel: **503 target turns → 59 inspected → 55 quality-pass → 20 ranked
candidates**. The 35 lower-ranked intervals were not quality failures.
[Filtering data](portfolio_release/data/voice_filtering.json) ·
[pipeline guide](voiceprep/RUN_PIPELINE.md).

## 6. Personalized Zero-Shot TTS

[Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
clones an approved reference without fine-tuning. Validated setup: Windows,
RTX 3060 Ti 8 GB, BF16 + SDPA, 24 kHz WAV. The Base integration does **not** supply
direct emotion instructions.

Emotion-aware selection ranks eligible same-speaker references and falls back to
the approved default when needed. Pseudo-labels are uncalibrated heuristics, distinct
from human labels. Current coverage is **0 for all six emotions**: 20 candidates
are unclassified, 7 are approved, and the default is not independently verified neutral.

One isolated worker retains the model and a four-entry RAM-only prompt cache.
A,A,B,A switching observed hits true,true,false,true, with one model load/two prompt
builds. Current consent, approval and byte integrity remain enforced. Explicit
preload generates no speech; no silent CPU/different-model fallback is used.

## 7. Research Toolkit

- Structured output, image/reference selection, fallback, scoped latency, RTF,
  PyTorch allocation, cache hits and explicit preload/cache-clear/unload.
- Gemini comparison: same dialogue/model/Voice, style metadata omitted vs applied.
- Local comparison: same dialogue/model/seed/options, fixed vs selected reference.
- User-operated private review `http://127.0.0.1:7862/` and reference comparison
  `http://127.0.0.1:7863/`; these are not public demo endpoints.
- Listening/similarity/pronunciation/naturalness ratings; unmeasured outcomes stay null.

## 8. Experimental Results

Historical saved records, **not new release-stage experiments**.
[Measurements JSON](portfolio_release/data/measurements.json) ·
[comparison CSV](portfolio_release/data/reference_comparison.csv).

| Measurement | Observation | Scope |
|---|---:|---|
| Warm server E2E, n=5 | mean **16.337 s**, median16.094 | Handler → audio ready, before record persistence |
| Warm browser, n=5 | mean **17.019 s**, median16.684 | Enter → unmuted media `playing`, not physical sound |
| Warm synthesis, n=5 | mean **13.079 s**, RTF **1.858** | Complete same7.04 s dialogue; excludes load/prompt/save |
| Final Cold, n=1 | server **35.062 s** / browser **35.231 s** | No preload |
| Provider Warm before/after, n=5 each | **18.047 → 15.489 s** | Excludes Gemini/browser; no statistical speed claim |
| Provider peak allocated/reserved | **2532.774 /2852 MiB** | PyTorch allocator, not total GPU usage |
| Warm prompt cache | **5/5 hits** | One model load/one prompt build |
| Fixed/emotion comparison | **12 outputs /6 same-reference pairs** | Fallback/control validation, not emotion improvement |

**Warm E2E ≤10 s and real-time full-waveform synthesis were not achieved.** The
earlier63.451 s Cold chat had different conditions; it cannot support a same-condition
74% improvement claim. Browser image observations are not emotion-alignment scores.

Historical operator listening: **4 rated outputs**, 1–5 scale; mean subjective speaker
similarity **2.50**, pronunciation **2.75**, naturalness **2.50**. Distinct-listener count
was not instrumented. This is not blinded independent MOS or production-quality proof.
[Listening summary](portfolio_release/data/listening_evaluation.json).
Qwen's own speaker encoder is an internal diagnostic, not independent Korean-calibrated
speaker verification. Objective speaker/emotion/naturalness gains remain unmeasured.

Historical Phase 6 offline suites: **188 app tests, 174 voiceprep tests (HTTP enabled), 83 local
worker tests**. The comparison UI's branding-only edit also passed14 focused HTTP/UI
tests. Four viewport renders and44 Mock browser checks passed in the UI validation. Prior
actual Gemini→Local generation/autoplay/replay succeeded; public screenshots are
authored examples/test tones. [Full technical summary](PUBLIC_PROJECT_SUMMARY.md).

Phase7 release checks: **204 offline app/packaging tests passed in the working tree
and204 in the separate source candidate**, using the existing installed environment.
The16 added tests cover metadata removal, pixel preservation, archive names and
unlisted/hash-modified ZIP entries. No new Live/GPU experiment or fresh installation
is implied. All20 image copies pass payload/pixel and metadata checks.

## 9. Installation & Usage

Validated application: Windows / Python3.11.7 / Gradio5.50.0. Retain existing working
environments/settings. For a **fresh** setup:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
# Never overwrite an existing configuration/key.
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
.\.venv311\Scripts\python.exe app.py
```

Open **http://127.0.0.1:7860/**. Default example configuration is Mock; its audio is
a test tone, not speech. Optional detached launch: [start-local.ps1](start-local.ps1).
Enter keys locally in `.env`, never in chat/commits. For Live, set `MOCK_MODE=false`
and `GEMINI_API_KEY`; models remain configurable. Source defaults retain the previously
validated `gemini-3.5-flash-lite` / `gemini-3.8-flash-lite-tts`. Check current provider
availability, terms, quota and billing for your account; free access is not guaranteed.

Local speech uses separate `.venv-zstts` and `.venv-voiceprep`, matching CUDA wheels,
pinned optional models and genuinely consented references. Do not install those
dependencies into the app environment. Guides: [local setup](local_tts/README.md),
[persistent session](local_tts/PERSISTENT_USAGE.md), [voiceprep](voiceprep/RUN_PIPELINE.md),
[review](voiceprep/REVIEW_UI.md). Select Local mode in **목소리** and optionally preload
in Research. Model weights/private data are not distributed.

```powershell
.\.venv311\Scripts\python.exe -m pytest tests -q
.\.venv311\Scripts\python.exe -m evaluation.release_audit
```

Independent suites need their own documented environment/discovery commands; do not
run root pytest across environments/checkpoints.

## 10. Project Structure

```text
app.py / config.py       Gradio app and environment configuration
core/                   dialogue, context, schemas, memory, providers, presentation
characters/original/    fictional persona and six original images
ui/                     white-theme CSS and page-local interactions
voiceprep/              offline preparation, approval, review/comparison
local_tts/              persistent CUDA backend and private worker contracts
evaluation/             controlled experiments, profiling, release-data/audit helpers
tests/                  offline app/security regressions
portfolio_release/      curated, anonymized research records
docs/                   final static website, four approved demo videos and evidence
```

## 11. Limitations

Local research prototype, not a production hosted service: no authentication or
comprehensive moderation. Session-only memory/replay (latest20 clips), no permanent
chat history. Browser audio/autoplay varies; actual mobile keyboards/Safari/physical
audio routing remain unverified. Emotion-reference effectiveness, independent speaker
verification, population listening studies and long-run GPU stability need further work.
Indirect reference selection must not be called trained/direct emotional TTS.

## 12. Privacy & Ethics

Voice analysis/cloning and public presentation require separately scoped permission.
The owner confirmed permission for the selected artwork, screenshots, short voice
excerpts and synthesized speech in the four demonstration videos. This is not a
blanket voice-cloning, training or redistribution license.

Original calls, standalone reference/generated WAVs, individual ASR transcripts,
embeddings, consent records, private configuration, keys and machine paths are not
included. Curated numerical aggregates do not disclose identities or transcript text.
Live chat text goes to Gemini; use non-sensitive inputs and review the
[service terms](https://ai.google.dev/gemini-api/terms). Offline guards are not a
complete OS/network sandbox. No third-party service endorsement is implied.

Use only the metadata-free character copies supplied in this repository; development
originals and private environments are preserved outside the release. See the
[media notice](MEDIA_NOTICE.md) and [license exclusions](LICENSE_SCOPE.md).
A bounded automated audit is not proof of zero secrets or legal clearance.

## 13. Third-party Models & Licenses

Qwen model/code: Apache-2.0; Community-1 weights: CC BY4.0 plus gated access/user
conditions; pyannote.audio code and Faster-Whisper/model conversion: MIT.
Weights are downloaded independently, not bundled. SDK licenses do not replace
Gemini service terms. FFmpeg/eSpeak binaries are not redistributed.
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md) lists official sources, tested versions
and remaining checks. [MIT scope](LICENSE_SCOPE.md) explicitly excludes third-party
materials, character artwork and audiovisual media. Selected media are authorized
for this project presentation, not covered by the MIT software grant.

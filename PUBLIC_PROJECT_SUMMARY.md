# SONG2 — Personalized Multimodal Character AI

Public technical summary · 2026-12-06 · **Work in progress — research prototype.**
Character: **송이**, a fictional adult friend. Existing pretrained services/models
are integrated; no new foundation model was trained or fine-tuned.

## Motivation and architecture

SONG2 connects persona-driven conversation, visual expression and consent-aware
voice personalization on a consumer GPU. It emphasizes the full engineering path
from authorized recordings to human-reviewed references and a usable character chat.
Emotion-reference selection is a research mechanism, not a demonstrated quality gain.

This independent research project explores how to
adapt current pretrained models to a Korean character-chat domain, build auditable
voice references from unstructured data, and carry research hypotheses through
controlled measurements into a usable service prototype. It is not an autonomous
agent, a newly trained model, or evidence of improved emotion-control performance.

```mermaid
flowchart LR
    U[User message] --> C[Persona / relationship / situation / recent context]
    C --> L[Gemini LLM]
    L --> J[Validated dialogue / emotion / intensity / style]
    J --> T[Text first]
    J --> I[Original image]
    J --> S[Fixed / emotion-aware reference selection]
    A[Authorized recording] --> D[Diarization + human target selection]
    D --> Q[Overlap exclusion / quality filtering / Korean ASR]
    Q --> H[Human listen / correct / approve]
    H --> R[Private Reference Bank]
    R --> S
    S --> W[Persistent Qwen + RAM prompt cache]
    W --> P[Controlled WAV handoff / message playback]
    J --> G[Optional Gemini TTS]
    G --> P
```

## LLM and conversation context

The official Google Gen AI SDK produces structured responses validated by Pydantic.
Six emotion labels and intensity[0,1] represent **the character's contextual reaction**,
not simply the user's mood. The same response drives dialogue, image and voice selection.
Live/API failures are explicit errors, not silent Mock/different-model fallback.

Context separates Character Persona, Relationship, Situation, Recent History, User
Information and Previous Emotion. Default memory is20 messages/10 exchanges per
session; an8,000 estimated-token budget drops oldest complete exchanges first. The
UTF-8 heuristic is not exact provider tokenization. There is no RAG/long-term DB.
Reset clears memory and suppresses stale results; displayed and spoken dialogue match.

**Live chat text/context go to Gemini. Private references/transcripts do not.**

## Voice data construction and human review

Local tools inspect format/channels and use Community-1 on a separate16 kHz waveform.
Reference extraction preserves native quality. A person identifies the intended
speaker per recording; speaker IDs are not identities. Overlap is excluded, not
claimed to be source-separated. Clipping, level, silence and continuous duration
filter3–10 s candidates; noise/ranking heuristics are not SNR or identity scores.
Faster-Whisper transcribes candidates only, locally on CPU INT8-family compute.

Actual extraction records:503 target turns;118 overlap rejects;326 non-overlap
duration rejects;59 inspected intervals;4 silence rejects;55 quality-pass intervals;
**20 retained candidates**. The remaining35 were lower-ranked, not quality failures.
No corpus WER/CER or diarization DER was measured.

Human review preserves original ASR, supports corrected text, and requires explicit
listening/transcript/single-speaker/completeness/noise/privacy checks. Automatic quality
pass cannot approve a reference. Approval-bound audio/text/config exports feed Qwen;
current consent, provenance, approval and byte integrity are checked. The historical
bank contains7 approved eligible references; unreviewed candidates remain ineligible.

## Personalized synthesis, selection and caching

Qwen3-TTS-12Hz-0.6B-Base runs on Windows, RTX3060 Ti8 GB, Python3.11.7,
PyTorch2.8.0+cu128, BF16/SDPA, producing24 kHz WAV. No fine-tuning or direct emotion
instruction is used. An isolated worker retains one model and a four-entry RAM prompt
cache. A,A,B,A reference switching observed hits true,true,false,true with one model
load/two prompt builds; four requests do not prove long-run leak absence. Explicit
preload generates no speech and is not subtracted from Cold costs.

Emotion-aware mode ranks eligible same-speaker references and falls back to the
approved default. Text/acoustic pseudo-labels are uncalibrated hypotheses, not Korean
SER ground truth. **All20 candidates are unclassified; eligible coverage is0 for each
of the six emotions.** The default is not independently verified neutral. The existing
6-case/12-output comparison used the same reference in all6 pairs: controlled
generation/fallback works, but emotional-expressiveness improvement is unverified.

## Actual measurements

Historical saved records, not new release-stage inference. Latency tests fixed the
complete dialogue/model/reference/seed/options; output duration was7.04 s.

| Scope | Actual observation |
|---|---|
| Warm server E2E, n=5 | mean16.337 s; median16.094; min15.805; max17.106 |
| Warm browser playing, n=5 | mean17.019 s; median16.684; min16.596; max17.675 |
| Warm synthesis, n=5 | mean13.079 s; mean RTF1.858; cache5/5 |
| Final Cold, n=1 | server35.062 s; browser35.231 s |
| Provider Warm before/after, n=5 each | mean18.047→15.489 s; excludes Gemini/browser |
| Provider peak allocated / reserved | 2532.774 /2852 MiB, PyTorch allocator |
| Earlier reference comparison |12 outputs;6 same-reference pairs;cache11/12 |

Server E2E ends at audio readiness before persistence. Provider timing excludes
Gemini/browser. RTF=synthesis/audio duration; excludes load/prompt/save. CUDA allocator
memory is not total-device VRAM. Browser `playing` is not physical sound; DOM/image
polling+rAF observations are not hardware paint latency. Older mutable image labels
are not alignment evidence. Overlapping intervals must not be added.

Provider improvement mainly reduces repeated validation/initialization overhead;
GPU-kernel speedup/significance is not established. OS cache/power/temperature were
not fully controlled. **Warm E2E≤10 s and real-time full-waveform synthesis were not
achieved.** The older63.451 s Cold chat had different conditions and cannot justify
a same-condition74% improvement claim.

## User listening and quality limits

Four historical rated outputs,1–5 scale: mean subjective speaker similarity **2.50**,
pronunciation **2.75**, naturalness **2.50**. Distinct-listener count was not instrumented.
This is exploratory operator feedback, not blinded independent MOS or production-quality
proof. Individual notes, voice identity, IDs and audio are not published.

Qwen's own encoder is only an internal diagnostic, not independent Korean-calibrated
speaker verification. Emotion alignment, independent objective consistency and
statistical naturalness improvement remain **unmeasured**. Better references and
controlled independent listening are needed; unfavorable results are not omitted.

## Final UI and verification

SONG2's white/Denim UI separates conversation, Voice and Research. It preserves
original square illustrations, readable Korean bubbles, independent scroll, a
44px composer/send control, real native audio progress and per-message replay.
Text/image precede speech; TTS errors preserve them. Replay is session-only for
the latest20 successful clips. The app is local research software, without production
authentication or comprehensive moderation.

Prior Phase5.1 actual Gemini→Local generation/autoplay/replay used1 LLM+1 local
synthesis. Its single1.927/17.662 s text/audio DOM observations are functional checks,
not replacements for Warm5. Current release checks use Mock/fabricated fixtures
without new inference. Four viewport sizes were inspected:1920×1080,1440×900,
768×1024,390×844. Actual mobile keyboards/Safari/physical audio remain unverified.
Real7862/7863 pages stay user-only; synthetic copies exercise those interfaces.

Phase6 regressions passed188 app tests,174 voiceprep tests with HTTP enabled,
83 local worker tests, and44 owned Mock browser checks. A branding-only comparison
UI edit passed14 focused HTTP/UI tests afterward. There are14 privacy-safe PNGs;
no new Gemini/Qwen inference was dispatched in this phase.

Phase7 added16 release-packaging tests. Both the working tree and separate source
candidate passed204 offline tests in the existing environment. Twenty image copies
retain identical payload/pixels after metadata removal. This is not a fresh dependency
installation test, new browser run or new inference/quality experiment.

Public example screenshots show authored conversations and synthetic fixtures, not new experimental evidence. Selected media excerpts are authorized for this presentation; underlying recordings, reference WAVs, transcripts and embeddings are excluded. See [media notice](MEDIA_NOTICE.md) and [license scope](LICENSE_SCOPE.md).

## Recorded demonstration and additional profiling

Three actual Gemini LLM + Local Fixed Qwen turns confirmed research-topic recall and emotion-to-image mapping (3/3; not emotion classification accuracy). Autoplay was observed in turns 2 and 3; turn 1 was manually replayed after a filming issue. One further Gemini TTS generation used Despina with the same public dialogue as an existing Local Qwen output, providing a qualitative feature demonstration, not a controlled provider ranking. See [demo record](docs/evidence/DEMO_RECORD.md).

Warm browser n=5 mean cumulative event observations: text 3.079 s, image ready 4.130 s, playing 17.019 s. Text/image are polling+rAF observation bounds, not physical display timing. The reference summary/select/resolve path was profiled at 8.714740 s before and 1.558504 s after (82.1% reduction), with current consent, approval and integrity checks retained. This is not an E2E or synthesis speedup.

## Evidence and next work

[Measurements](docs/evidence/data/measurements.json) ·
[filter funnel](docs/evidence/data/voice_filtering.json) ·
[listening](docs/evidence/data/listening_evaluation.json) ·
[comparison CSV](docs/evidence/data/reference_comparison.csv) ·
[notices](THIRD_PARTY_NOTICES.md) · [reproduction guide](docs/evidence/REPRODUCIBILITY.md).

Future: improve authorized reference quality, human-label emotions, compare distinct
matched references with independent raters, and investigate streaming under a separate
approved study. None of these future steps is claimed complete.

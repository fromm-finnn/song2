> Production record for the v2 edit. The main video was subsequently shortened; see [Demo record](DEMO_RECORD.md).

# SONG2 — Premium Demo Refinement / v2

**Personalized Multimodal Character AI** · 2026-12-06

Four actual MP4s, four redesigned thumbnails and inspected representative frames.
This is a separate v2 delivery. Original films, captured footage and WAVs remain unchanged.
No product UI, model, application configuration or homepage changes; no external publication.

## Videos

| Deliverable | Duration | Format |
|---|---:|---|
| Main Demo v2 | 2:44.916 | 1920×1080 / 30fps / H.264 / AAC |
| 01 Character Chat v2 | 1:19.584 | Same |
| 02 Voice Construction v2 | 0:41.433 | Same |
| 03 TTS Evaluation v2 | 1:01.049 | Same |

AAC is stereo, 48kHz. All include actual speech, not Mock tones. No background music.
The main film meets the requested 2:30–3:30 range.

Thumbnails: Main, 01,
02, 03.

## Design changes

- **UI first:** the recorded viewport now uses 85.1% of the 1080p frame, versus
  65.6% in v1. Compact 49px header and 60px caption bands replace large title margins.
  Source aspect ratios are preserved; no character/UI distortion or AI upscaling.
- Actual v1 footage is 1600×850. Enlarging/reframing it does not create new native
  1920px source detail. Review/comparison footage uses clearly visible editorial
  close-ups; surrounding browser/page whitespace is cropped, not redesigned.
- White/#30343C/#737780 with Denim #7695A7 and Deep Accent #526E80. Minimal borders,
  no music, heavy navy, decorative gradients or unnecessary transitions.
- **Installed fonts:** Noto Sans KR variable, weights 400/500, for Korean; Segoe UI
  for English. Korean sample glyphs were tested against the missing-glyph rendering
  and visually inspected. No font or package was installed or distributed.
- Section headings are 40px, captions 22px, diagram labels 20–25px. Openings are
  3 seconds. Oversized slide headings are removed; large numerals are limited to
  actual chart values. Font rendering proof.
- Thumbnails use the original approved illustration at a large scale and a large
  real UI crop, rather than a title over a miniature screenshot. Source artwork
  is composited proportionally; no character generation or art redesign.

## What is real, reused or editorial

### Actual character interaction

The previous three **real Gemini LLM + Local Qwen3-TTS** turns are reused, including
the research-topic memory reply and happy→shy image change. Captions identify
Gemini's context/memory/structured-emotion role, text/image-first delivery, Local
speech, autoplay and earlier-message replay. No new LLM/Qwen request was needed.

The first completed response remains a disclosed manual replay after the v1
filming observer issue. The later two responses were observed autoplaying in the
original recording. Original browser control rendering/capture cadence is retained;
no fake progress display has been painted over the application.

Silent synthesis waits are shortened and labeled. Actual utterances are not cut,
replaced with other texts, accelerated, or time-stretched. Voice settings/preload
are labeled captured stills. The live/model implementation evidence remains the
original measured run, not a fresh v2 performance validation.

### New actual Gemini TTS

One new successful speech generation uses **gemini-3.8-flash-lite-tts / Despina**
through the existing provider. The identical third public-demo dialogue, emotion
shy, intensity 0.60 and voice style are used; Local Qwen's exact original WAV is
reused. Only the public demo dialogue/style go to Gemini: **no private reference
audio, call audio or call transcript is sent externally**.

| Condition | Mechanism | Audio shown |
|---|---|---|
| A — Gemini TTS | `speech_metadata.style` conditioning, selected built-in voice | New actual 10.73s output |
| B — Local Qwen3-TTS Base | Approved reference/prompt-cache-based personalized timbre | Existing actual 5.92s output |

The provider panel is an **edited audio presentation, not an app screenshot or
new app feature**. Waveforms are calculated from the corresponding real WAVs;
the moving cursor/time reflects the edited file playback. It is not a decorative
waveform or a claim of fresh browser playback. Both utterances play in full.

This is a **qualitative feature demonstration**. Voices/providers and durations
differ; it is not an objective ranking, controlled speaker-consistency experiment,
or proof that either model has superior emotional expressiveness.

Gemini request latency was 3,561.57ms, separate from its 10.73s output duration.
There were **two bounded client transport attempts**: the first failed with a
connection error in the restricted environment, followed by one explicitly
approved network-enabled attempt that succeeded. No automatic retry loop or model
fallback. Provider-side receipt/billing of the failed transport attempt is unknown.
Fresh successful generations: Gemini TTS **1**, Gemini LLM **0**, Local Qwen **0**.
[Sanitized provider evidence](PROVIDER_DEMO_EVIDENCE_V2.json).

The existing Research comparison fixes a provider within each experiment, so it
was not modified or misrepresented as a cross-provider comparison interface.

## Diagrams and results

- System architecture: explicit online and offline
  modules/edges. The approved Reference Bank conditions Qwen, whose persistent
  worker connects to the online TTS Provider. Gemini generates dialogue/emotion;
  image selection and TTS form parallel output branches. Animation is explanatory,
  not live execution tracing or measured stage timing. No SER/training module added.
- Data construction graphic: staged reveal of 39:35 audio →
  1,070 total turns → 503 target → 385 nonoverlap → 59 duration-pass → 55 quality-pass
  → top 20. Bars are proportional to actual turn counts; the duration is separate.
  **35 quality-pass candidates were rank-limited, not rejected for poor quality.**
- Actual review footage is enlarged so approved audio, corrected transcript,
  human checks and approval controls are legible. Original ASR/identifiers remain
  concealed; no approval, transcript, rating or selection is changed for filming.
- Latency graphic: controlled local-provider means
  **18.05s → 15.49s / 14.2%**, historical n=5. Warm Server E2E **16.337s**, browser
  unmuted `playing` **17.019s**, TTS synthesis **13.079s**, cache hits **5/5**.
  These are different scopes, not additive bars or new v2 measurements.
- Listening graphic: all **4 rated outputs** average
  **2.50 / 2.75 / 2.50**, separately from selected example A **4 / 5 / 4**.
  No independent-listener count, blinded MOS, confidence interval or new ratings.
- Reference A/B footage reuses the existing same-model/text/seed/parameter
  comparison; prerecording is labeled. It is separate from the cross-provider demo.
- Limitations: six emotion pairs used the same fallback
  reference; emotion-control improvement remains unproved. Warm E2E≤10s and
  real-time full-waveform synthesis were not achieved. No training/fine-tuning claim.

## Verification

- All four final MP4s passed complete FFmpeg decode, 1920×1080, exact **30/1** fps,
  H.264 and AAC. Container checks are not the sole visual acceptance criterion.
- **24 speech placements** correlate with their exact source WAVs in final AAC;
  all matched, maximum measured file-placement offset **0.67ms**. All complete
  speech intervals retained. This is mux verification, not physical speaker or
  hardware-paint latency measurement. Original CDP capture scheduling remains a limit.
- Korean glyph tests passed. Final decoded frames—not just source PNGs—were
  extracted from every chapter, including actual speaking controls, review,
  provider audio, architecture, filter stages, scores and results.
- Representative full-resolution frames/contact sheets were visually inspected.
  Initial opening overlap, node word-breaking and thumbnail non-upscaling were
  corrected; subsequent frames show readable captions, large UI, complete controls,
  proportional imagery and connected diagram edges. No known credentials, private
  paths, personal identifiers or whole-call disclosure in the inspected frames.
- The speech excerpts remain limited to existing human-approved public-safe
  references and scripted demo dialogues. Free-text notes/other candidates remain
  concealed. Text-pattern scanning and visual sampling are useful checks, not an
  absolute privacy guarantee for every pixel/time instant.
- v1 preservation snapshot: **24/24 files hash-identical**, including old outputs,
  source recordings and source WAVs. Existing private pipeline protection check:
  **53/53 unchanged**. New artifacts are in separate ignored folders.
- Regression: **212 tests passed**, 58 existing upstream warnings. Five new tests
  cover Korean glyphs, caption bounds, diagram label widths, HD graphic dimensions
  and even codec-compatible UI geometry. No model/dependency/environment changes.

Evidence: technical QA,
frame index, representative frames,
edited chapter timeline.

## Remaining limits and handoff

Public use permission was already confirmed; it was not repeatedly requested or
written into old consent snapshots. No automatic approval, new human listening
scores, ASR/diarization, independent SER/speaker benchmark or new optimization run.
Gemini style inputs demonstrate supported control plumbing, not newly measured
emotion accuracy. Final human listening on the intended playback device remains
useful before publication. No YouTube upload, GitHub push or Pages change occurred.

Production-only helpers: `evaluation.video_v2_data`, `evaluation.video_v2`,
`evaluation.video_v2_verify`. Running the editor does not generate speech; the
one-call data helper uses an attempt ledger and validated cache to prevent silent
re-generation. Raw WAVs/attempt logs remain local and excluded from this public folder.

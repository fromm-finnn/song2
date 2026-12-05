# SONG2 — Hypothesis, conditions and observed results

These are **historical recorded observations**, not new Phase7 inference experiments.
See [measurements](data/measurements.json), [comparison CSV](data/reference_comparison.csv),
[listening aggregates](data/listening_evaluation.json) and [filtering](data/voice_filtering.json).

## Hypothesis and test design

Hypothesis: *emotion-matched reference selection improves speech expressiveness while
maintaining the same character speaker identity.*

- Baseline: fixed approved default reference (not independently human-verified neutral).
- Proposed: eligible same-speaker reference selected by LLM emotion, with fallback.
- Hold model/revision, target dialogue, seed and generation parameters fixed within
  each pair. Local default seed20261205; BF16/SDPA; Base clone API, no emotion instruction.
- Six intended emotions are scenario labels, not measured/human-verified voice emotion.

## What the comparison actually established

12 outputs /6 pairs; Proposed falls back6 times; all6 pairs use the SAME reference.
Cache hits11/12. All20 candidates are pseudo-unclassified;7 are approved eligible;
human-labeled emotion coverage is0/6. Automatic quality pass is not human approval.

This validates the controlled generation/fallback machinery, **not the hypothesis**.
Do not present output differences as effects of emotional reference matching.
Speaker Similarity, Emotion Alignment and statistical Naturalness improvement remain
unmeasured. The model's own encoder is not an independent Korean-calibrated verifier.

## Latency and memory

| Observation | Mean / value | Scope |
|---|---:|---|
| Warm LLM n5 |1.981s | Actual Gemini response stage |
| Warm server E2E n5 |16.337444s | Handler to audio-ready, before record persistence |
| Warm server median / min / max |16.09435 /15.80492 /17.10613s | Same server scope |
| Warm browser playing n5 |17.01944s | Enter to actual unmuted `playing` event |
| Browser median / min / max |16.6843 /16.5961 /17.6749s | Not physical sound output |
| Warm synthesis n5 |13.079440s | Full same7.04s output; excludes load/prompt/save |
| Warm RTF / cache |1.857875 /5 of5 | Synthesis seconds / generated duration |
| Final Cold server / browser n1 |35.06157 /35.231s | No preload, not cleared OS disk cache |
| Provider before / after Warm5 |18.046940 /15.488736s | Excludes LLM and browser |
| Provider peak allocated / reserved |2532.774 /2852MiB | PyTorch allocator, not total-device VRAM |

The provider decrease is approximately14.18% in observed means; samples are small
and GPU power/temperature/OS cache were not fully controlled. No statistical kernel
speedup or general production latency guarantee is claimed. Repeated validation and
initialization overhead were reduced while preserving fresh consent/integrity checks.
The old63.451s Cold chat used different conditions: it is not a74% controlled gain.
Warm E2E≤10s and real-time full-waveform synthesis were **not achieved**.

## All recorded human listening ratings

The local numeric exporter scans all completed comparison-job metadata available at
packaging time and includes valid1–5 ratings whose `listened` flag is true. No IDs,
audio, free-text notes or per-person records are exported. This is all eligible saved
feedback, not a favorable subset; pending/unrated outputs are not assigned scores.

| Metric | Rated outputs | Mean | Median | Min–max |
|---|---:|---:|---:|---:|
| Subjective speaker similarity |4|2.50|2.50|1–4|
| Pronunciation accuracy |4|2.75|2.50|1–5|
| Naturalness |4|2.50|2.50|1–4|

Distinct listener count and rater independence were not instrumented. These are
exploratory operator ratings, not blinded MOS or confidence intervals. Data quality
and perceptual resemblance need further work; no production-quality claim follows.

## Data construction outcomes

503 target turns;118 overlap exclusions;326 duration exclusions;59 unique intervals
inspected;4 silence rejections;55 quality-pass; top20 retained and35 rank-limited.
Retained waveform duration: mean5.2345167s, median4.6931979s, range3.3787917–7.6295s,
total104.6903333s. These are frame-count durations, not rounded turn boundaries.
Extraction34.031893s; candidate-only ASR model load0.943487s/inference30.618949s.
No corpus WER/CER/DER was measured; heuristic ranking is not perceptual ground truth.

## Validity limits

Single local setup, small datasets, no independent listeners or multilingual quality
study, no calibrated SER benchmark, no long-run GPU leak proof. Browser DOM/rAF
observations are polling bounds, not hardware paint timestamps. Four cache-switch
requests (A,A,B,A→hitT,T,F,T) are a reuse check, not a stability study. The public
screenshots are labeled Mock/synthetic examples, not experimental voice evidence.

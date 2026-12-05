# SONG2 — Engineering problems and verified responses

Condensed from implementation/progress records. This is not a copy of private logs,
transcripts or the full chronological notebook. No new fixes/experiments in Phase7.

## 1. Provider timeouts vs application defects

**Observed:** an earlier configured Gemini model returned HTTP504; minimal REST and
SDK-stream probes also timed out (the latter with no chunks). A separately authorized
Flash-family cross-check succeeded and the working configuration was retained.
**Lesson:** keep explicit provider errors, bounded probes and no silent Mock/model
fallback. The provider/network internal cause was not established; do not claim it
was repaired merely because a different model worked. No model change in Phase7.

## 2. Distorted playback was not evidence of a damaged reference

**Observed:** synthetic tests exposed hard clipping for out-of-range decoded floats;
the save path gained finite/range validation and recorded attenuation when needed.
Actual tested reference samples then matched same-interval extraction within PCM
quantization; an exact tested WAV was reported clean via WinMM but distorted in FFplay.
**Response:** separate decoder/sample conversion from player diagnostics; preserve
native-rate reference extraction independently from16kHz diarization input. Windows
playback defaults to the verified WinMM route with explicit errors/no silent fallback.
**Limit:** this does not identify the FFplay/SDL/driver internal cause or establish
quality for every speaker/segment. Synthetic clipping and actual playback issues
must not be conflated.

## 3. Private WAV handoff and Gradio's path validation

**Observed:** generation could succeed while Gradio rejected the outside-project WAV.
**Response:** validate generated PCM, copy only that allowed generated artifact into
the existing private upload/cache root, and keep reference directories inaccessible.
Message UI discards incoming client media/path objects rather than echoing them.
**Evidence:** path/stale-result regressions plus historical actual text→image→local
speech→autoplay/replay verification. No broad private `allowed_paths` exemption.

## 4. Review UI REQUEST_INVALID

**Observed:** owned browser navigation from another local service reproduced the
same generic failure; top-level entry was incorrectly handled like a cross-origin API.
**Response:** permit only exact root GET/HEAD document navigation at entry. Keep
Host/Origin/CSRF/method/body/ID/revision/consent guards on mutation/media endpoints;
return bounded fixed reason codes without echoing personal values.
**Evidence:** synthetic browser/HTTP draft and approval flow, CLI-compatible approval
binding and byte-preserved private records. Consent flags were not auto-set.

## 5. Latency optimization without bypassing consent

**Observed:** repeated initialization, prompt construction and validation/file work
added cost alongside autoregressive synthesis.
**Response:** isolated persistent model, RAM LRU prompt cache, explicit preload and
request-local validation snapshots; recheck mutable consent/approval/hashes at critical
boundaries. Mutation tests cover revocation and same-size/mtime tampering.
**Evidence:** same-target provider Warm5 means18.047→15.489s; A,A,B,A reuse check;
cache5/5 in Warm app measurements. Synthesis remains the main bottleneck. No kernel
rewrite, new model training or≤10s E2E result is claimed.

## 6. Converting a research dashboard into a character-chat prototype

**Response:** contained original images, Korean bubble wrapping, independent history
scroll, compact composer, native message audio progress/replay, stale-response tokens,
and separate Voice/Research. Public fixtures—not private user chats—tested layouts.
**Evidence:** four viewport renders and44 Mock browser checks. Real OS mobile keyboard,
Safari and physical sound timing remain outside verified scope.

## 7. A negative research result is still a useful finding

All20 conservative emotion pseudo-labels remain unclassified; matching references
are absent and Proposed correctly falls back. All6 compared pairs use the same
reference. Do not force labels for a persuasive demo or claim emotion improvement.
Human voice ratings are also reported without hiding low scores. Future matched-
reference studies require better approved data and independent listening.

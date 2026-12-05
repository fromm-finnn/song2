# Local voiceprep review

Phase 4.6-C comparison is now a **separate** user-only service at
`http://127.0.0.1:7863/`. Its watcher automatically exports valid approvals made
here, without changing this review endpoint's approval behavior. No automatic
synthesis occurs: select approved references and click comparison in that UI.
See [validation guide](./VALIDATION_UI.md). This review server itself still has
no export or synthesis action.

Standalone Python 3.11 stdlib server; no installs, models, ASR, export, TTS, Gradio changes or outbound requests. Run from the project root with the existing voiceprep interpreter:

```powershell
.\.venv-voiceprep\Scripts\python.exe -m voiceprep.review --config '<outside-project-private-config.json>' --recording '<32-lowercase-hex-recording-ID>' --port 7862
```

Open the printed `http://127.0.0.1:7862/` yourself. Links from another page are supported only as top-level GET/HEAD navigation to the exact static entry page. `localhost` as the target host, LAN addresses, proxy hostnames, external API/media requests, iframe entry and cross-origin mutations remain rejected. Keep a manually launched terminal open; Ctrl+C stops it. Only a listening URL or fixed error code is printed. There are no HTTP request logs. The agent must never open the real UI or read its JSON/audio endpoints: transcripts and audio are for the user's local browser only.

After a server restart, refresh the browser entry page to obtain its new session/CSRF token. Copy any unsaved edits locally first; restarting does not preserve browser-only input. Saved review files and ASR remain untouched. Cookies are scoped by port name so separate local review instances do not overwrite each other's session.

## Specific request errors

The previous generic REQUEST_INVALID on opening a link was reproduced and fixed: normal same-site/cross-site **navigation** had been incorrectly treated as an external API request. This failure occurs before consent inspection and is distinct from actual missing consent.

| Code | Meaning / action |
| --- | --- |
| HOST_REJECTED | Open the exact printed 127.0.0.1 URL, not a localhost alias/proxy. |
| FETCH_SITE_REJECTED / ORIGIN_REJECTED | External data request/frame or wrong request origin; use the entry page. |
| SESSION_REQUIRED / CSRF_INVALID | Refresh the entry page after preserving unsaved local input. |
| CONTENT_TYPE_INVALID / JSON_INVALID | POST must contain valid UTF8 JSON; application/json with optional UTF8 charset is accepted. |
| PAYLOAD_FIELDS_INVALID | The five fields are action, candidate_id, revision, transcript, flags. Recording is bound by server CLI, not client payload. |
| CANDIDATE_ID_INVALID / REVISION_INVALID / REVIEW_FLAGS_INVALID | Candidate ID, review revision or six boolean fields are malformed; reload state. |
| REVIEW_STALE | Another save changed the file; reload after preserving unsaved input. |
| ANALYSIS_CONSENT_REQUIRED / CLONING_CONSENT_REQUIRED | Genuine existing consent settings are required; the UI never changes them. |

Errors include fixed codes/explanations only, never the rejected IDs, headers, paths, tokens or transcripts. Validated candidate media remains read-only. Approval continues through existing pipeline checks and writes the same CLI-compatible approval binding. Permission statements in chat do not toggle file booleans.

`GET http://127.0.0.1:7862/health` returns only `{"status":"ok"}`. It is a liveness check with no config/candidate/transcript reads, no session token and no private details. A healthy process does **not** prove current consent, candidate validity or ASR readiness. Startup and actual review requests validate those separately. Agents may check this endpoint without opening the real UI.

The existing pipeline must already have a recording, explicit speaker selection, extracted candidates and ASR review file. This UI never runs those stages. `REVIEW_REQUIRED` means the existing ASR review is not ready. `--synthetic` is only for owned fixtures accepted by the existing configuration validator under `voiceprep/outputs/fixtures`; it does not bypass validation for private data.

Select a candidate, listen using the HTML5 player, compare the read-only original ASR, and edit the transcript. The six checkboxes match the pipeline's exact human-review flags: `listened`, `transcript_verified`, `single_speaker_verified`, `complete_sentence_verified`, `noise_acceptable`, `no_private_information`. They are restored from saved human edits and never automatically checked by playback or saving.

- **초안 저장** saves only the edited transcript and explicit checkbox values. It permits an empty draft, up to 2000 characters.
- **이 후보 제외** saves those edits and marks this candidate excluded. This minimal UI does not undo exclusion.
- **명시적으로 승인** is the only route to `pipeline.approve()`. It requires all six flags, a nonblank transcript, a nonexcluded candidate and the existing cloning-consent fields. There is no startup approval, automatic approval, export or clone button. Do not have an agent press approval on real data.

`ANALYSIS_CONSENT_REQUIRED`, `CLONING_CONSENT_REQUIRED`, and `HUMAN_REVIEW_REQUIRED` have Korean explanations. The UI never changes consent. Durations, peak, clipping, RMS and threshold-based silence are existing measurements; noise flatness and ranking remain explicitly labeled heuristics, not perceptual quality, SNR or speaker-identity verification. Browser playback success does not establish listening quality or a playback-backend diagnosis.

Every data operation rereads configuration and reuses `pipeline.candidates()` to validate consent, original-source hash, selection/diarization binding, quality settings and candidate-audio hashes. Only validated, bounded PCM16 candidate WAV bytes are served, with single-range support; there is no arbitrary file route. The draft changes only editable review fields, preserving all IDs, hashes, original ASR text/segments and other metadata. Original ASR files remain untouched. Edits invalidate existing pipeline approval bindings; no export is performed.

Each browser snapshot carries the exact review-file SHA-256 revision. Saves reject already changed files with `REVIEW_STALE`; reload and review again. Requests in this process are serialized and the digest is checked again immediately before writing. This is optimistic concurrency, not a transactional filesystem lock shared with external tools: stop other review writers during a save/approval. Changing candidates discards unsaved edits for the previous candidate. Reload also discards unsaved edits. Closing the page does not save anything.

The server binds strictly to `127.0.0.1`. Host and Origin validation, a per-process HttpOnly SameSite cookie, a CSRF header, bounded JSON bodies, CSP, no external assets/CORS, no-store responses and text-only rendering protect local requests. Nothing uses browser storage. Local browsers, extensions, screen recording and other programs running as the user remain outside this minimal server's trust boundary. Restarting the process invalidates the browser session; reload its entry page.

## Owned tests for the main agent

Tests fabricate config/audio/ASR/review entirely in temporary directories. They do not enumerate or access actual private voice data, models, credentials or existing outputs. The explicit approval unit test spies on `approve()` and does not create approvals. Default tests have no HTTP server; the optional smoke uses a child process with the real offline audit hook, validates network denial and only serves fabricated data. No agent DOM inspection is needed.

```powershell
.\.venv-voiceprep\Scripts\python.exe -m unittest voiceprep.test_review -v
$env:VOICEPREP_REVIEW_HTTP_SMOKE = '1'
.\.venv-voiceprep\Scripts\python.exe -m unittest voiceprep.test_review -v
Remove-Item Env:VOICEPREP_REVIEW_HTTP_SMOKE
```

Latest verification: full voiceprep suite **88 passed** with HTTP smoke enabled (24 review/controller/HTTP tests), compileall and pip check pass. Owned synthetic actual-browser tests reproduced the old link error before fixing, then confirmed same-site and cross-site navigation, audio playback ending, draft edits, preserved original ASR and explicit synthetic approval. HTTP tests verify actual synthetic approval files plus consent reload/revocation, strict origin/CSRF/method/MIME/ID/revision checks. No real-data approval or clone was performed. Existing SONGI tests: **93 passed**. No new packages were installed.

The real user review server is running at **http://127.0.0.1:7862/** with 20 SPEAKER_01 candidates after local extraction/ASR. Main checked only `/health` (200, fixed status ok) on this real server, never its page/state/audio. Actual candidate listening/transcript accuracy are for the user to verify. All 20 were initially unreviewed and there were zero approval records. Choose a candidate, listen, correct the text, and click **초안 저장** before changing selection. There is no need to rerun extraction or ASR. Only approve after personally checking the six review items and genuine existing cloning consent; the server does not edit consent or synthesize speech.

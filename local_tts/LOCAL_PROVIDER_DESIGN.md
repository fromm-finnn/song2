# Local TTS provider boundary — design only

No changes to the running Gradio/Gemini app, app environment, TTSProvider or UI in this phase. Human voice quality must be reviewed before integration. Current executable is an independent persistent terminal session, not an HTTP service or machine RPC adapter.

## Preferred future connection

Keep `.venv311` Gradio separate from `.venv-zstts`. An app-side adapter launches an allowlisted worker executable with `subprocess` and communicates via bounded local pipes (one worker, one active GPU job, explicit close). Prefer pipes to an HTTP listener: no port/CORS/access-token surface, and no audio upload is required. The future machine RPC framing/adapter is **not implemented** by the current terminal menu protocol.

The worker privately loads its config, reference and exact transcript once authorized by the user; the app never needs to receive these or any speaker embedding. It owns a single reference prompt and releases it on switch/reset/consent revocation. A reference token is opaque and session-scoped, never a real name/path/content hash. No arbitrary file path, URL, pickle or embedding accepted over requests.

| Operation | Future request | Future response |
| --- | --- | --- |
| Synthesize | random request/session token, dialogue, language, anonymous reference token, generation seed/settings | request token, UUID WAV handle, model/dtype/backend, cache hit, durations/RTF, redacted memory metrics |
| Clear reference | session token | cleared; model remains loaded |
| Release worker | session token | drop model/prompt, exit process |
| Failure | none implicitly retried | fixed code: consent/input, GPU/OOM, busy, timeout, stale, worker exit |

The existing application contract `generate(CharacterResponse, mode) -> AudioResult` can be wrapped later. The local adapter would synthesize the **identical dialogue**, report the fixed Base model and an anonymous Voice handle, and preserve provider errors. It must not report that `emotion`, `intensity`, `voice_style` were applied when they were not. Capability flags should explicitly state `supports_emotion_instruction=false`, `supports_reference_selection=false` and `streaming=false` for this implementation. Gemini remains available through explicit provider selection only, never silent fallback. Existing Baseline/Proposed Gemini comparisons must not be relabeled as local emotion comparisons.

## Integration safety gates (future)

- Bounded queue and text length; one generation at a time protects 8GB VRAM. Refuse changes while generating or serialize them explicitly.
- Application request IDs/session generation tokens cancel delivery after reset; a dispatched GPU computation may finish, but its old audio cannot play in a new chat. A timeout must not silently submit another synthesis. Stopping a worker releases its CUDA context but may leave a partial UUID file; clean only owned derived outputs, never the reference.
- App adapter captures/drains all pipes without logging dialogue or raw exceptions; status/error fields have strict allowlists. A worker crash is a fixed error, not an exception traceback.
- Serve only generated UUID WAVs from a controlled output directory after explicit user approval; never expose the source/config/embedding directory through Gradio allowed_paths or a static-file server. Personal generated speech remains sensitive.
- If HTTP is eventually chosen, bind **127.0.0.1 only**, no external bind/share/tunnel, authenticated local requests and origin checks, strict payload limits, fixed output handles and no raw request/body logs. These controls are design requirements, not implemented features.
- User validates the four Korean lines, transcript fidelity/timbre/naturalness; separate sustained-memory and reference-change tests precede integration. No ASR/SER/diarization/automatic reference bank in this phase.

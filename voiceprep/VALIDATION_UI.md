# Local reference comparison UI

## 현재 바로 사용할 순서

평가 서버는 `http://127.0.0.1:7863/`에서 실행 중이다. 기존 검수 서버는
`http://127.0.0.1:7862/`이며 중단하지 않았다.

1. 7862에서 직접 음성 청취, 전사 수정, 검수 체크, 명시적 승인을 완료한다.
2. 7863의 **새로 불러오기**를 누른다. 승인 export 감시는 3초 주기이며,
   목록이 빈 동안 화면은 자동 polling하지 않는다.
3. 승인 참조 1~4개와 고정 비교 문장 하나를 선택하고 **비교 생성**을 누른다.
   참조가 N개면 Qwen 로컬 합성 N회다. 외부 API 호출은 없다. 첫 요청에서만 모델을
   로딩하고 참조별 첫 prompt를 구성한다. 이후 같은 참조는 RAM 캐시를 재사용한다.
4. 원본 참조와 생성 결과를 각각 직접 재생한다. 음색 유사성/발음/자연스러움을 1~5로
   입력하고 직접 청취를 체크한 뒤 **평가 저장** → **최적 참조 선택**을 한다.
   이것은 주관적 평가이며 자동 cosine 측정이 아니다.
5. 필요하면 **프롬프트 캐시 비우기** 또는 **모델 언로드**로 GPU 메모리를 해제한다.
   진행 중 작업에는 두 동작이 차단된다. OOM/실패는 자동 재시도하지 않는다.

개인 참조가 승인되기 전에는 평가 UI/연결만 준비한다. 구현 당시 승인 0개였으므로 실제
개인 합성이나 품질·GPU 성능 검증을 완료한 것으로 해석하지 않는다. 같은 seed도 GPU의
완전한 비트 단위 결정성을 보장하지 않는다. 현재 Base 모델은 감정 지시문 제어를 지원하지 않는다.

This separate user-operated UI defaults to `127.0.0.1:7863`. The existing review
server remains on `7862`; SONGI remains separate. Actual pages, state, transcripts
and audio are user-only. An agent may inspect only the real server's `/health`,
whose inherited response is exactly `{"status":"ok"}`. Do not open a real UI in
agent tools. No actual private data or models are needed for these UI tests.

## Launch (user only)

Use the existing evaluation runtime with the established ZSTTS environment.
The backend checks that environment; do not install or change environments to
follow this guide. From the project root:

```text
<existing-python> -m voiceprep.validation --config <local-private-config> --recording <32-lowercase-hex-recording-id>
```

PowerShell 재실행 예시 (프로젝트 루트, 기존 비공개 recording ID를 직접 입력):

```powershell
.\.venv-voiceprep\Scripts\python.exe -m voiceprep.validation --config '..\SONGI_PRIVATE_VOICE\metadata\config.private.json' --recording '<기존 32자리 recording ID>' --port 7863
```

이미 7863 서버가 실행 중이면 중복 실행하지 않는다. 재시작하면 RAM 캐시는 초기화되지만
저장된 승인/export/WAV/평가/선택은 보존된다. 중단된 작업은 실패 상태로 남고 자동 재실행하지 않는다.

Optional `--port` changes the evaluation port; default `7863`. `--synthetic` is
only for owned fixtures and does not waive the service's fixture/path checks.
Arguments use the inherited `SafeParser`; errors emit fixed codes without raw
argument/config/exception details or tracebacks. Startup does not open a browser,
install dependencies, download models, load a GPU model or generate audio.
GPU inference starts only after an explicit, valid Generate comparison request.
The runtime entry point applies the existing offline policy in its own process.

## Human workflow

1. Review, edit and explicitly approve references using the existing review UI.
   The evaluation service watches existing approvals and exports eligible
   references in the background. It must never approve or generate on startup.
   With no references the page shows approval waiting and disables generation.
2. Refresh the evaluation page. Directly check 1–4 approved references; none is
   automatically selected. Choose one of the four public Korean target lines
   supplied by the service. There is no custom target text input.
3. Read the fixed model, revision, language, seed, parameters and cache limits.
   Click **Generate comparison** to submit exactly
   `{"action":"generate","candidate_ids":["..."],"target_slot":0}` (slot 0–3).
   This is the only generation path. The frontend does not retry mutations.
4. Play results manually. No player starts automatically; media uses
   `preload="none"`. Pending/running jobs poll state every 1.5 seconds. Manual
   refresh submits `{"action":"refresh"}` then reads state. When state is
   unavailable, refresh retries the read so the page can recover.
5. Each result starts with an unchecked listened checkbox and empty 1–5 speaker
   similarity, pronunciation and naturalness selectors. Existing saved ratings
   are shown separately; polling does not fill or reset a user's draft controls.
   Check direct listening, enter all three scores and optionally up to 1000
   characters of notes, then save. Unrated results remain `null`; no quality
   scores or listening claims are synthesized.
6. Explicitly choose a result as the best reference after saving a valid rating.
   The service must verify that rating again. There is no automatic selection.
   Cache clearing and model unloading are separate explicit buttons.

Rating payload:

```json
{"action":"rate","job_id":"...","audio_id":"...","listened":true,"speaker_similarity":3,"pronunciation":4,"naturalness":5,"notes":""}
```

Best-reference payload: `{"action":"select","job_id":"...","audio_id":"..."}`.
Cache/unload payloads: `{"action":"clear_cache"}` / `{"action":"unload"}`.
All checks, ratings, notes, and reference selections stay in page memory until
explicitly submitted. A page reload discards unsaved drafts. Polling preserves
existing result players and draft controls. Background exports appear on a
manual refresh when no generation job is busy.

## Local result locations and restart behavior

Paths below are relative to the configured local workspace, not the project
checkout. They describe the backend layout; the UI does not accept paths or
expose a file-browsing endpoint.

```text
<workspace>/processed/validation/<jobUUID>/
    <generated WAV files>
    results.csv

<workspace>/metadata/validation/<recordingUUID>/
    <validation metadata>
```

Generated WAVs and that job's results.csv share the short job UUID directory.
This layout limits Windows path length by keeping the recording UUID out of
the generated-audio path. Validation metadata remains under the separate
recording UUID directory. Keep these local results private; do not copy them
into the project or publish them automatically. A CSV or WAV does not establish
human listening or a quality score; unrated results remain null.

On server restart the backend marks orphaned queued/running jobs with
`WORKER_INTERRUPTED`. The UI explains the interruption; it does not resume or
retry those jobs. Review their status and submit a fresh comparison only by an
explicit user action. Startup continues to watch approvals/export references
only. With the currently reported zero approved references, the expected screen
is approval waiting, with generation disabled and no synthesis.

## Fixed error support

The UI renders only allowlisted codes and static explanations. It never displays
raw worker messages, configuration values or exception details. Unknown codes
receive the fixed generic error. Worker startup, exit, I/O and protocol failures
point to the existing runtime or job status; inference/job failures do not
trigger retries. `CUDA_OOM` identifies GPU memory exhaustion;
`CUDA_BF16_REQUIRED` identifies the required CUDA precision support.
`ENVIRONMENT_VERSION_CHANGED`, `ZSTTS_ENVIRONMENT_REQUIRED` and
`MODEL_SNAPSHOT_INVALID` ask the user to verify the established environment or
pinned local model, without installing, downloading or changing them.
`REFERENCE_CHANGED` and `REFERENCE_FORMAT_INVALID` ask the user to check the
existing reference. Approval/export and rating errors retain their specific
fixed guidance. These messages do not bypass backend checks or authorize a new
generation.

## Measurements and limits

Each result reads the existing PersistentSession metrics: `model_load_s`,
`prompt_build_s`, `cache_hit`, `synthesis_s`, `audio_duration_s`, and `rtf`.
CUDA allocator `allocated_mib`, `reserved_mib`, `peak_allocated_mib`, and
`peak_reserved_mib` come from `synthesis_memory` and from
`model_memory.after` / `prompt_memory.after`. A null phase is unmeasured, as on
a cache hit. These numbers are not total physical GPU use or free VRAM. Times
are server durations, not browser time to first sound. No subjective quality is
inferred from these metrics. The page explicitly states
`supports_emotion_instruction=false`: the Base model has no instruction-based
emotion control.

## Service and server integration assumptions

- The main implementation supplies `voiceprep.validation_service.ValidationService`
  with constructor `(config_path, recording, synthetic=False)` and methods
  `start()`, `close()`, `state()`, `mutate(payload)`, `audio(audio_id)` (WAV bytes).
  `start()` must return promptly after starting the approval/export watcher;
  `close()` must stop it and clean up the worker. The CLI calls `close()` in
  `finally`, including after startup or server failures.
- The existing `review.ReviewServer(controller, port, page_html=None)` accepts
  this service directly. Its existing handler renders `self.server.page_html`.
  Default review HTML stays unchanged. No handler, endpoint or security bypass
  is introduced here: `/api/state`, `/api/review`, `/audio/<32-hex-id>.wav`, `/`
  and `/health` use inherited Host/Origin/session/CSRF/CSP/range/error checks.
- State has `settings:{model,revision,language,seed,generation_parameters,targets,
  prompt_cache_capacity,max_references}`, four immutable public Korean targets,
  cache capacity 4, max references 4; `references:[{candidate_id,reference_id,
  audio_id,duration_s,transcript}]`; `jobs:[{job_id,status,error,settings,items:
  [{audio_id,candidate_id,reference_id,target_slot,metrics,rating}]}]`;
  `worker:{running,busy}`; `selected:null|{job_id,audio_id,candidate_id}`;
  `export_errors:[{candidate_id,code}]`. Reference audio IDs are candidate UUIDs;
  all media IDs must fit the inherited lowercase 32-hex allowlist. Public state
  must never include paths, raw configs, credentials, raw exception text or
  unapproved reference transcripts. `queued`, `pending`, `accepted`, `running`
  or `worker.busy=true` keep polling active.
- `mutate()` returns `{"accepted":true,"job_id":"..."}` for generate and simple
  flag acknowledgements for rate/select; the UI rereads canonical state after each successful
  mutation. The backend enforces reference count, approvals, immutable settings,
  target slots, job/audio ownership, worker serialization, rating ranges,
  `listened is True`, notes length, and rating-before-selection. Browser gating
  is convenience only. Approval revocation/source verification stays backend
  enforced. Startup/export watching must never generate.
- Service failures crossing the inherited HTTP boundary must be
  `common.PrepError` with an allowlisted static code. New fixed validation codes
  are in [validation.py](./validation.py); registration occurs only when its
  `main()` starts (or an owned test helper explicitly registers them), not on
  import. Existing review action/error wording is not overwritten. Unknown
  codes/raw exceptions collapse to inherited `REVIEW_FAILED` in HTTP and
  `VALIDATION_FAILED` in the CLI. Job/export error displays independently use a
  static frontend lookup and never render arbitrary error messages.
  All currently supplied service failure codes, including approval/export
  validation, changed settings/audio, listening ratings, interrupted jobs,
  bridge/worker failures, CUDA requirements, the pinned model and the required
  ZSTTS environment, have fixed server and frontend messages.
- All assets are inline with existing `__NONCE__` / `__CSRF__` replacement.
  Dynamic text uses safe DOM text nodes. There is no browser storage, external
  asset, extra API, or automatic audio playback.

## Verified tests (2026-12-05)

143 voiceprep tests passed with HTTP smoke enabled and no skips; 50 local TTS
tests and 93 existing app tests also passed. Three environment pip checks and
source compileall passed. No model/GPU/private-speech synthesis was performed.
The real store/export session/worker/audio/rating path was exercised with a
fabricated backend and owned silence only, never interpreted as quality data.
An actual browser on owned test-tone servers verified two players, explicit
rating save and best selection, unchecked/null defaults and approval-wait gating.
Populated desktop/mobile layouts passed at 1280/390px after fixing overflow.

Reproduction uses the same explicit HTTP flag as the review suite:

```text
.\.venv-voiceprep\Scripts\python.exe -m unittest voiceprep.test_validation_ui
```

Set `VOICEPREP_REVIEW_HTTP_SMOKE=1` for the child-process HTTP tests. The fixture
is an in-memory fake service with fabricated text and a one-second test tone,
not speech. It does not import the real service or read config/media files.
The launch tests mock both the service module and runtime offline setup.

For an owned browser test, launch this disposable child with the existing
interpreter and open only the returned owned ephemeral port:

```text
<existing-python> -c "from voiceprep.test_validation_ui import serve_fixture; serve_fixture()"
```

Use `serve_fixture(empty=True)` in a separate disposable child for approval
waiting. Stop only these owned child processes when done. Main's browser checks
should cover unchecked references/listening and null scores; manual generation;
test-tone playback; all rating gates and selection; preserving a draft and
playing audio across a busy-job poll; export-error messaging; cache/unload;
empty state; a double click sending at most one mutation; desktop/mobile layout;
and recovering from a state-read failure. The simple fake completes generation
immediately; busy/error-state browser scenarios require main to alter only the
owned fake state or intercept owned fixture responses. Fake-service checks do
not prove the real validation service's security or generation behavior.

After editing HTML/CSS, restart the owned fixture process before browser testing:
the page is loaded into process memory at import, so reloading the old server
does not pick up a file edit. The mobile styles let native audio shrink inside
nested cards, wrap unbroken UUIDs, and include padding/borders in width limits;
they do not hide horizontal overflow. Retest the populated references/results
at 390px (document scroll width must not exceed viewport width), playback and
rating controls, and the existing 1280px desktop layout. The static containment
regression checks CSS safeguards; it does not establish browser layout success.

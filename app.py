import atexit
import base64
import html
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from config import (ASSET_DIR, CHARACTER_PROFILE, SYSTEM_PROMPT, HOST, PORT,
                    MAX_MEMORY_TURNS, MAX_INPUT_CHARS, MOCK_MODE, GEMINI_API_KEY,
                    GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS, GEMINI_TEMPERATURE,
                    GEMINI_MAX_OUTPUT_TOKENS, GEMINI_THINKING_LEVEL, GEMINI_TTS_MODEL, GEMINI_TTS_VOICE,
                    GEMINI_TTS_TIMEOUT_SECONDS, TTS_ENABLED, AUDIO_AUTOPLAY,
                    AUDIO_DIR, RESULTS_DIR, CONTEXT_TOKEN_BUDGET, ROOT_DIR,
                    LOCAL_TTS_PRIVATE_ROOT, LOCAL_TTS_CONFIG_PATH, LOCAL_TTS_RECORDING_ID)

# Gradio copies component audio into its cache. Keep those copies private too,
# including when Gemini and Local samples are used in the same browser session.
os.environ["GRADIO_TEMP_DIR"] = str(LOCAL_TTS_PRIVATE_ROOT / "processed" / "gradio")
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
from core.llm import GeminiLLM, LLMError, MockLLM, build_persona
from core.memory import SlidingWindowMemory
from core.safety import image_for_emotion, safe_response, validate_input
from core.schemas import CharacterResponse, Emotion
from core.tts import GeminiTTS, MockTTS, TTSError, validate_wav
from core.research import save_record
from core.context import build_context
from core.voice import VOICE_CANDIDATES, PREVIEW_TEXT, VoicePreviewBank, save_profile_voice
from core.chat_ui import plain_history, remember_clip, render_history


with CHARACTER_PROFILE.open(encoding="utf-8") as file:
    PROFILE = json.load(file)
MEMORY = SlidingWindowMemory(MAX_MEMORY_TURNS)
PERSONA = build_persona(PROFILE, SYSTEM_PROMPT.read_text(encoding="utf-8"))
LLM = MockLLM() if MOCK_MODE else GeminiLLM(
    GEMINI_API_KEY, GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS,
    GEMINI_TEMPERATURE, GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_THINKING_LEVEL if GEMINI_MODEL.startswith("gemini-3.") else None,
)
VOICE = GEMINI_TTS_VOICE or PROFILE["voice"]["voice_name"]
TTS = MockTTS(AUDIO_DIR, VOICE) if MOCK_MODE else GeminiTTS(
    GEMINI_API_KEY, GEMINI_TTS_MODEL, VOICE, AUDIO_DIR, GEMINI_TTS_TIMEOUT_SECONDS)
_GATE_LOCK = RLock()
_ACTIVE = {}
_BUSY = set()
_LOCAL_LOCK = RLock()
_LOCAL_BROKER = None
_LOCAL_CONTROL_BUSY = False
TTS_BACKENDS = (("Gemini TTS", "gemini"), ("Local ZS fixed", "fixed"),
                ("Local ZS emotion", "emotion"))
LOCAL_ERROR_MESSAGE = "로컬 음성 생성에 실패했습니다. 승인된 참조와 로컬 설정을 확인해주세요."
LOCAL_ERRORS = {
    "local_recording_missing": "로컬 녹음 ID를 설정하거나 후보 녹음을 준비해주세요.",
    "local_recording_ambiguous": "후보 녹음이 여러 개입니다. LOCAL_TTS_RECORDING_ID를 지정해주세요.",
    "local_recording_invalid": "로컬 녹음 ID 형식을 확인해주세요.",
    "local_private_root": "로컬 음성 저장소는 프로젝트 밖의 전용 폴더여야 합니다.",
}
LOCAL_ERROR_CODES = frozenset({
    "APPROVED_REFERENCE_REQUIRED", "REFERENCE_CHANGED", "REFERENCE_VALIDATION_FAILED",
    "CONSENT_REQUIRED", "CLONING_CONSENT_REQUIRED", "ANALYSIS_CONSENT_REQUIRED",
    "APPROVAL_STALE", "CONFIG_INVALID", "MODEL_SNAPSHOT_INVALID", "CUDA_OOM",
    "WORKER_START_FAILED", "WORKER_EXITED", "WORKER_TIMEOUT", "WORKER_FAILED",
    "LOCAL_TTS_BUSY", "LOCAL_TTS_CLOSED", "JOB_FAILED", "INFERENCE_FAILED",
})
MODE_LABEL = "MOCK · 오프라인 규칙 기반 테스트" if MOCK_MODE else f"LIVE · {GEMINI_MODEL}"
READY_STATUS = "메시지를 입력해줘."
if not MOCK_MODE and not GEMINI_API_KEY:
    READY_STATUS = "오류: Live Mode에 GEMINI_API_KEY가 없습니다. .env 설정 후 재시작하세요."
ASSET_ERRORS = [emotion.value for emotion in Emotion if not (ASSET_DIR / f"{emotion.value}.webp").is_file()]
if ASSET_ERRORS:
    READY_STATUS += " 이미지 누락: " + ", ".join(ASSET_ERRORS)


def new_session():
    # A callable State initializer runs separately for each browser session.
    return {"session_id": str(uuid.uuid4()), "emotion": "neutral", "intensity": 0.0,
            "tts_backend": "gemini",
            "voice": GEMINI_TTS_VOICE or PROFILE["voice"]["voice_name"]}


def _private_root():
    root, project = Path(LOCAL_TTS_PRIVATE_ROOT).resolve(), ROOT_DIR.resolve()
    if root.is_relative_to(project) or project.is_relative_to(root):
        raise TTSError("local_private_root", LOCAL_ERRORS["local_private_root"])
    return root


def _local_recording_id(root):
    """Discover names only, never read candidate/config/transcript contents here."""
    recording = LOCAL_TTS_RECORDING_ID
    if recording:
        if not re.fullmatch(r"[0-9a-f]{32}", recording):
            raise TTSError("local_recording_invalid", LOCAL_ERRORS["local_recording_invalid"])
        return recording
    suffix = ".candidates.private.json"
    recordings = {path.name[:-len(suffix)] for path in (root / "metadata").glob("*" + suffix)
                  if re.fullmatch(r"[0-9a-f]{32}", path.name[:-len(suffix)]) and path.is_file()}
    if len(recordings) != 1:
        code = "local_recording_ambiguous" if recordings else "local_recording_missing"
        raise TTSError(code, LOCAL_ERRORS[code])
    return recordings.pop()


def local_provider(reference_mode):
    """One shared lazy broker; caller holds _LOCAL_LOCK through generation."""
    global _LOCAL_BROKER
    if reference_mode not in {"fixed", "emotion"}:
        raise ValueError("Invalid local reference mode")
    with _LOCAL_LOCK:
        if _LOCAL_BROKER is None:
            root = _private_root()
            recording = _local_recording_id(root)
            from core.local_tts import LocalTTSBroker, LocalTTSProvider
            # Worker prepares/checks its bank on synthesis or explicit preload.
            # Do not dispatch a duplicate bank job from provider construction.
            _LOCAL_BROKER = LocalTTSBroker(LOCAL_TTS_CONFIG_PATH, recording, root)
        else:
            from core.local_tts import LocalTTSProvider
        return LocalTTSProvider(_LOCAL_BROKER, reference_mode=reference_mode)


def _close_local_broker():
    with _LOCAL_LOCK:
        if _LOCAL_BROKER is not None:
            try:
                _LOCAL_BROKER.close()
            except Exception:
                pass  # Shutdown must not emit private worker exception details.


atexit.register(_close_local_broker)


def choose_tts_backend(backend, state):
    state = dict(state or new_session())
    with _GATE_LOCK:
        if state["session_id"] in _BUSY or _LOCAL_CONTROL_BUSY:
            return (gr.skip(), "음성 생성이 끝난 뒤 모드를 선택해주세요.",
                    *[gr.skip() for _ in range(5)], gr.update(value=state.get("tts_backend", "gemini")))
        if backend not in {value for _, value in TTS_BACKENDS}:
            return (gr.skip(), "음성 모드를 확인해주세요.", *[gr.skip() for _ in range(5)],
                    gr.update(value=state.get("tts_backend", "gemini")))
        state["tts_backend"] = backend
        # Past records keep their frozen mode. Clear stale players/comparison;
        # an explicit comparison still uses the last turn's mode, never this UI value.
    return (state, "선택한 음성 모드는 다음 응답부터 적용됩니다.", None, None, None, {},
            gr.update(interactive=False), gr.update(value=backend))


def local_broker_control(action, state=None):
    global _LOCAL_CONTROL_BUSY
    with _GATE_LOCK:
        if _BUSY or _LOCAL_CONTROL_BUSY or not _LOCAL_LOCK.acquire(blocking=False):
            return "음성 생성이 끝난 뒤 로컬 음성 관리를 실행해주세요."
        _LOCAL_CONTROL_BUSY = True
    try:
        if action not in {"preload", "clear_cache", "unload"}:
            return "로컬 음성 관리 요청을 확인해주세요."
        if action == "preload":
            started = time.perf_counter()
            provider = local_provider("fixed")
            if getattr(provider.broker, "busy", False):
                return "음성 생성이 끝난 뒤 로컬 음성 관리를 실행해주세요."
            # Only selection fields enter the preload job; no target text is
            # dispatched. No session dialogue, private reference or WAV in UI.
            target = CharacterResponse(dialogue="Local preload", emotion="neutral",
                                       intensity=0.0, voice_style="neutral")
            result = provider.broker.preload(target, reference_mode="fixed")
            metrics = _public_local(result).get("metrics", {})
            metrics["server_preload_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return "로컬 사전 준비 완료 · 음성 생성 없음 · 서버 측정\n\n`" + json.dumps(metrics, sort_keys=True) + "`"
        if _LOCAL_BROKER is None:
            return "로컬 음성이 아직 로드되지 않았습니다."
        if getattr(_LOCAL_BROKER, "busy", False):
            return "음성 생성이 끝난 뒤 로컬 음성 관리를 실행해주세요."
        getattr(_LOCAL_BROKER, action)()
        return "로컬 캐시를 비웠습니다." if action == "clear_cache" else "로컬 모델을 해제했습니다."
    except Exception:
        return "로컬 음성 관리에 실패했습니다. 로컬 설정을 확인해주세요."
    finally:
        _LOCAL_LOCK.release()
        with _GATE_LOCK:
            _LOCAL_CONTROL_BUSY = False


def clear_local_cache(state):
    return local_broker_control("clear_cache", state)


def unload_local_model(state):
    return local_broker_control("unload", state)


def preload_local_model(state):
    return local_broker_control("preload", state)


def voice_provider(voice, output_dir=None):
    if output_dir is None and voice == TTS.voice:
        return TTS
    directory = output_dir or AUDIO_DIR
    if TTS.provider == 'mock':
        return MockTTS(directory, voice)
    return GeminiTTS(GEMINI_API_KEY, TTS.model, voice, directory, GEMINI_TTS_TIMEOUT_SECONDS)


PREVIEWS = VoicePreviewBank(AUDIO_DIR / 'voice_previews', voice_provider, TTS.model, TTS.provider)


def preview_voices(text, selected, approved=False, all_candidates=False):
    """Only an explicit UI action dispatches TTS; never invokes the LLM."""
    results = {}
    voices = list(VOICE_CANDIDATES) if all_candidates else [selected]
    if any(voice not in VOICE_CANDIDATES for voice in voices):
        yield (*[gr.skip() for _ in VOICE_CANDIDATES], {}, '후보 Voice를 선택해주세요.')
        return
    if TTS.provider != 'mock' and not approved:
        yield (*[gr.skip() for _ in VOICE_CANDIDATES], {}, '실제 TTS 요청 승인 체크가 필요해요. 선택 1개 최대 1회 / 전체 최대 4회, LLM 호출 없음.')
        return
    yield (*[None for _ in VOICE_CANDIDATES], {}, '미리듣기 생성 중… 동일 대사·모델·스타일, Voice만 변경합니다.')
    message = ''
    for voice in voices:
        try:
            results[voice] = PREVIEWS.preview(text, voice, allow_live=approved)
        except (TTSError, ValueError, OSError) as error:
            message = str(error) if isinstance(error, TTSError) else '미리듣기 입력·파일 설정을 확인해주세요.'
            break  # Do not continue spending quota after the first failure.
        yield (*[(results.get(v, {}).get('audio') or {}).get('path') for v in VOICE_CANDIDATES], results,
               f'{voice} 준비 완료 · ' + ('MOCK 검증음, 합성 음성이 아닙니다.' if TTS.provider == 'mock' else '이어서 비교 생성 중…'))
    calls = sum(item['api_calls_this_action'] for item in results.values())
    final = message or ('MOCK 검증음 비교 완료 · 실제 Voice 품질 검증 아님' if TTS.provider == 'mock'
                        else f'미리듣기 준비 완료 · 이번 작업 TTS {calls}회, LLM 0회. 재생 버튼으로 비교해보세요.')
    yield (*[(results.get(v, {}).get('audio') or {}).get('path') for v in VOICE_CANDIDATES], results, final)


def preview_selected(text, selected, approved):
    yield from preview_voices(text, selected, approved, False)


def preview_all(text, selected, approved):
    yield from preview_voices(text, selected, approved, True)


def choose_voice(voice, state):
    """Save only the Voice field and use it for this session's future turns."""
    state = dict(state or new_session())
    message = ''
    with _GATE_LOCK:
        if state['session_id'] in _BUSY:
            message = '대화 생성이 끝난 뒤 Voice를 선택해주세요.'
        elif voice not in VOICE_CANDIDATES:
            message = '후보 Voice를 선택해주세요.'
        elif GEMINI_TTS_VOICE and GEMINI_TTS_VOICE != voice:
            message = 'GEMINI_TTS_VOICE 환경변수가 Voice를 고정하고 있어요. .env에서 해당 값을 비우고 재시작한 뒤 선택해주세요. 설정은 변경하지 않았어요.'
        else:
            try:
                updated = save_profile_voice(CHARACTER_PROFILE, voice)
                PROFILE['voice'] = updated['voice']
                state['voice'] = voice
                state.pop('last_turn', None)
            except (OSError, ValueError):
                message = '프로필 저장에 실패했어요. 기존 Voice를 유지했어요.'
    if message:
        return (gr.skip(), message, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    return (state, f'{voice}를 프로필에 저장했어요. 다음 응답부터 적용됩니다.',
            None, None, None, {}, gr.update(interactive=False), f'선택한 목소리 · {voice}')


def forget_session(state):
    if state:
        with _GATE_LOCK:
            _ACTIVE.pop(state["session_id"], None)
            _BUSY.discard(state["session_id"])
            MEMORY.clear(state["session_id"])


def begin_request(state):
    with _GATE_LOCK:
        sid = state["session_id"]
        if sid in _BUSY or _LOCAL_CONTROL_BUSY:
            return None
        token = uuid.uuid4().hex
        _ACTIVE[sid] = token
        _BUSY.add(sid)
        return token


def is_current(state, token):
    with _GATE_LOCK:
        return _ACTIVE.get(state["session_id"]) == token


def finish_request(state, token):
    with _GATE_LOCK:
        if _ACTIVE.get(state["session_id"]) == token:
            _BUSY.discard(state["session_id"])


def respond(message, history, state, request_token=None):
    history = history or []
    state = dict(state or new_session())
    sid = state["session_id"]
    start = time.perf_counter()
    llm_ms = None
    try:
        text = validate_input(message or "", MAX_INPUT_CHARS)
        bundle = build_context(PROFILE, PERSONA, MEMORY.get(sid), text, state, CONTEXT_TOKEN_BUDGET)
        context = bundle.history
        llm_start = time.perf_counter()
        try:
            result = safe_response(LLM.generate(text, context, bundle.system))
        finally:
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)
        asset = image_for_emotion(ASSET_DIR, result.emotion)
        with _GATE_LOCK:
            if request_token is not None and not is_current(state, request_token):
                raise LLMError("cancelled", "초기화된 이전 요청은 저장하거나 재생하지 않았어.")
            MEMORY.add_exchange(sid, text, result.dialogue)
        history = history + [{"role": "user", "content": text}, {"role": "assistant", "content": result.dialogue}]
        state.update(emotion=result.emotion.value, intensity=result.intensity, voice_style=result.voice_style)
        debug = {
            "mode": LLM.mode, "llm_provider": "mock" if LLM.mode == "mock" else "google-genai", "model": LLM.model,
            "tts_provider": TTS.provider, "tts_model": TTS.model, "voice": state.get('voice', TTS.voice),
            "emotion": result.emotion.value, "intensity": result.intensity, "voice_style": result.voice_style,
            "llm_latency_ms": llm_ms,
            "total_latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "context_messages": len(context), "image_asset": asset.name,
            "context": bundle.debug,
            "structured_output": result.model_dump(mode="json"),
        }
        return history, str(asset), result.emotion.value, result.intensity, debug, state, "", "응답 완료"
    except (LLMError, ValueError, FileNotFoundError) as error:
        # No failed/invalid turn is committed, and the last valid image is retained.
        code = error.code if isinstance(error, LLMError) else "validation_error"
        category = getattr(error, "category", code)
        message_text = str(error) if isinstance(error, (LLMError, FileNotFoundError)) else "입력을 확인해줘. 빈 메시지·길이 제한·형식을 확인해줘."
    except Exception:
        code, message_text = "internal_error", "응답 처리 중 오류가 발생했어. 자동 재시도나 Mock 대체는 하지 않았어."
        category = code
    debug = {"mode": LLM.mode, "model": LLM.model, "llm_latency_ms": llm_ms,
             "total_latency_ms": round((time.perf_counter() - start) * 1000, 2),
             "error": {"code": code, "category": category, "message": message_text}, "structured_output": None}
    # Invalid emotion/JSON falls back to the LAST VALID image; never fabricate a model response.
    fallback = ASSET_DIR / f"{state['emotion']}.webp"
    return history, str(fallback) if fallback.is_file() else None, state["emotion"], state["intensity"], debug, state, message, "오류: " + message_text


def reset(state):
    backend = (state or {}).get("tts_backend", "gemini")
    forget_session(state)
    fresh = new_session()
    if backend in {"gemini", "fixed", "emotion"}:
        fresh["tts_backend"] = backend
    return [], str(ASSET_DIR / "neutral.webp"), "neutral", 0.0, {}, fresh, "", "대화와 메모리가 초기화되었습니다."


def _record(message_text, response, debug, test_case_id="", tts_backend="gemini"):
    return {"turn_id": uuid.uuid4().hex, "test_case_id": test_case_id,
            "created_at": datetime.now(timezone.utc).isoformat(), "mode": LLM.mode,
            "user_input": message_text, **response.model_dump(mode="json"),
            "llm_model": LLM.model, "tts_backend": tts_backend,
            "tts_provider": TTS.provider if tts_backend == "gemini" else "qwen3-local",
            "tts_model": TTS.model if tts_backend == "gemini" else None,
            "voice": debug['voice'] if tts_backend == "gemini" else None,
            "context": debug.get('context'),
            "llm_latency_ms": debug["llm_latency_ms"], "image_asset": debug["image_asset"],
            "baseline": None, "proposed": None, "subjective_scores": None,
            "automated_speech_metrics": None}


def _is_local(record):
    # Classification is independent of a successful synthesis: failed/disabled
    # Local turns must never enter the shared Gemini results directory either.
    return (record.get("tts_backend", "gemini") in {"fixed", "emotion"}
            or record.get("tts_provider") == "qwen3-local"
            or any((record.get(mode) or {}).get("provider") == "qwen3-local"
                   for mode in ("baseline", "proposed")))


def _public_local(metadata):
    """Only anonymous selection, fallback, cache and numeric measurements reach UI."""
    if not isinstance(metadata, dict):
        return {}
    selection = metadata.get("selection", metadata.get("selection_anonymous")) or {}
    metrics = metadata.get("metrics") or {}
    if not isinstance(selection, dict) or not isinstance(metrics, dict):
        return {}
    enums = {
        "reference_mode": {"fixed", "emotion"},
        "requested_emotion": {item.value for item in Emotion},
        "reference_emotion": {item.value for item in Emotion} | {"unclassified"},
        "emotion_source": {"human", "pseudo", "unclassified"},
        "fallback_reason": {None, "FIXED_DEFAULT", "REQUESTED_EMOTION_UNAVAILABLE"},
        "reason": {None, "FIXED_DEFAULT", "REQUESTED_EMOTION_UNAVAILABLE"},
    }
    anonymous = {key: value for key, value in selection.items()
                 if key in enums and (value is None or isinstance(value, str)) and value in enums[key]}
    for key in ("reference_id", "candidate_id"):
        value = selection.get(key)
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value):
            anonymous[key] = value
    for key in ("fixed", "fallback", "baseline_neutral_verified", "reference_neutral_verified",
                "voice_style_applied", "emotion_control_verified", "calibrated"):
        if type(selection.get(key)) is bool:
            anonymous[key] = selection[key]
    numeric_keys = {"intensity", "rank_score", "request_index", "prompt_cache_size", "prompt_cache_capacity",
                    "prompt_cache_evictions", "model_load_s", "prompt_build_s", "synthesis_s", "audio_duration_s",
                    "rtf", "sample_rate", "frames", "wav_save_s", "request_total_s", "model_load_count",
                    "prompt_build_count", "peak_allocated_mib", "peak_reserved_mib",
                    "preload_count", "backend_initialization_s", "reference_validation_s",
                    "reference_recheck_s", "prompt_cache_lookup_s", "cache_cleanup_s",
                    "memory_snapshot_s", "worker_initialization_s", "bank_build_s",
                    "reference_selection_s", "reference_validation_before_s",
                    "reference_validation_after_s", "worker_job_total_s"}
    def numbers(values):
        return {key: value for key, value in values.items() if key in numeric_keys
                and type(value) in (int, float) and math.isfinite(value) and value >= 0}
    anonymous.update(numbers({key: selection[key] for key in ("intensity", "rank_score") if key in selection}))
    measured = numbers(metrics)
    if type(metrics.get("cache_hit")) is bool:
        measured["cache_hit"] = metrics["cache_hit"]
    for key in ("initial_memory", "synthesis_memory", "steady_memory"):
        if isinstance(metrics.get(key), dict):
            measured[key] = {name: value for name, value in metrics[key].items()
                             if name in {"allocated_mib", "reserved_mib", "peak_allocated_mib", "peak_reserved_mib"}
                             and type(value) in (int, float) and math.isfinite(value) and value >= 0}
    public = {"selection": anonymous, "metrics": measured}
    if type(metadata.get("seed")) is int and metadata["seed"] >= 0:
        public["seed"] = metadata["seed"]
    revision = metadata.get("revision")
    if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision):
        public["revision"] = revision
    parameters = metadata.get("generation_parameters")
    if isinstance(parameters, dict):
        numeric_parameters = {"max_new_tokens", "top_k", "top_p", "temperature", "repetition_penalty",
                              "subtalker_top_k", "subtalker_top_p", "subtalker_temperature"}
        boolean_parameters = {"do_sample", "subtalker_dosample", "non_streaming_mode"}
        public["generation_parameters"] = {
            key: value for key, value in parameters.items()
            if (key in boolean_parameters and type(value) is bool)
            or (key in numeric_parameters and type(value) in (int, float) and math.isfinite(value) and value >= 0)}
    return public


def _public_local_model(record):
    model = record.get("tts_model")
    # The provider normally supplies a pinned repository ID, never its disk path.
    return model if isinstance(model, str) and re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)?", model) else "qwen3-local"


def _public_record(record):
    if not _is_local(record):
        return record
    public = dict(record, voice="approved-local-speaker", tts_model=_public_local_model(record))
    if "server_stages_ms" in public:
        public["server_stages_ms"] = _public_server_stages(public["server_stages_ms"])
    for mode in ("baseline", "proposed"):
        audio = record.get(mode)
        if audio:
            public[mode] = {key: audio.get(key) for key in
                            ("mode", "provider", "latency_ms", "simulated", "error") if key in audio}
            public[mode]["local"] = _public_local(audio.get("local"))
            public[mode]["server_stages_ms"] = _public_server_stages(audio.get("server_stages_ms"))
    return public


def _public_server_stages(values):
    keys = {"local_provider_init_ms", "broker_generate_ms", "gradio_wav_validate_copy_ms",
            "handler_text_image_yield_ms", "handler_audio_ready_ms", "handler_pre_persist_ms",
            "record_persist_ms", "handler_final_yield_ms"}
    return {key: value for key, value in (values.items() if isinstance(values, dict) else ())
            if key in keys and type(value) in (int, float) and math.isfinite(value) and value >= 0}


def _local_debug(debug, record):
    if _is_local(record):
        debug.update(tts_provider="qwen3-local", tts_model=_public_local_model(record),
                     voice="approved-local-speaker", tts_backend=record.get("tts_backend", "fixed"))
        debug["local"] = _public_local((record.get("proposed") or {}).get("local"))
    return debug


def _persist(record, debug):
    started = time.perf_counter()
    try:
        if _is_local(record):
            root = _private_root()
            directory = (root / "metadata" / "songi_records").resolve()
            if not directory.is_relative_to(root):
                raise TTSError("local_private_root", LOCAL_ERRORS["local_private_root"])
        else:
            directory = RESULTS_DIR
        path = save_record(record, directory)
        debug["research_record"] = path.name
    except (OSError, ValueError, TTSError):
        debug["record_warning"] = "측정 기록을 저장하지 못했습니다. 텍스트·이미지·음성은 유지합니다."
    finally:
        # Live handler measurement; its own write is outside the saved snapshot.
        debug.setdefault("server_stages_ms", {})["record_persist_ms"] = round(
            (time.perf_counter() - started) * 1000, 2)


def _cache_local_audio(source):
    """Hand Gradio only a validated generated WAV already in its private cache.

    Gradio 5.50 rejects outside-project output paths before copying to cache.
    Do not solve this by allowing the reference/private workspace as a whole.
    """
    from voiceprep.common import inside, local_path
    root = local_path(str(_private_root()), ROOT_DIR)
    source = inside(local_path(str(source), ROOT_DIR), root / 'processed' / 'local_tts')
    cache = local_path(gr.utils.get_upload_folder(), ROOT_DIR)
    if not cache.is_relative_to(root / 'processed' / 'gradio'):
        raise TTSError('local_audio_path', LOCAL_ERROR_MESSAGE)
    if not source.is_file() or not 0 < source.stat().st_size <= 30 * 1024 * 1024:
        raise TTSError('local_audio_path', LOCAL_ERROR_MESSAGE)
    with source.open('rb') as stream:
        data = stream.read(30 * 1024 * 1024 + 1)
    validate_wav(data)
    cache.mkdir(parents=True, exist_ok=True)
    destination = inside(cache / (uuid.uuid4().hex + '.wav'), root / 'processed' / 'gradio')
    with destination.open('xb') as stream:
        stream.write(data)
    return destination


def _generate_audio(record, mode):
    start = time.perf_counter()
    stages = {}
    try:
        response = CharacterResponse.model_validate({key: record[key] for key in ("dialogue", "emotion", "intensity", "voice_style")})
        if _is_local(record):
            with _LOCAL_LOCK:
                started = time.perf_counter()
                try:
                    provider = local_provider(record["tts_backend"])
                finally:
                    stages["local_provider_init_ms"] = round((time.perf_counter() - started) * 1000, 2)
                if record["tts_model"] is not None and (record["tts_model"], record["voice"]) != (provider.model, provider.voice):
                    raise TTSError("local_binding_changed", LOCAL_ERROR_MESSAGE)
                record.update(tts_model=provider.model, voice=provider.voice)
                started = time.perf_counter()
                try:
                    audio = provider.generate(response, mode)
                finally:
                    stages["broker_generate_ms"] = round((time.perf_counter() - started) * 1000, 2)
                # Only generated processed WAVs may be handed to a component.
                # Never expose references, arbitrary files or a broad allowed_paths.
                started = time.perf_counter()
                try:
                    path, root = Path(audio.path).resolve(), _private_root()
                    processed = root / "processed"
                    if (processed.resolve() != processed or not path.is_relative_to(processed)
                            or path.suffix.lower() != ".wav" or not path.is_file()):
                        raise TTSError("local_audio_path", LOCAL_ERROR_MESSAGE)
                    record[mode] = dict(audio.to_dict(), path=str(_cache_local_audio(path)))
                finally:
                    stages["gradio_wav_validate_copy_ms"] = round((time.perf_counter() - started) * 1000, 2)
        else:
            provider = voice_provider(record['voice'])
            audio = provider.generate(response, mode)
            record[mode] = audio.to_dict()
    except TTSError as error:
        local = _is_local(record)
        record[mode] = {"mode": mode, "model": record['tts_model'], "voice": record['voice'],
                        "latency_ms": round((time.perf_counter() - start) * 1000, 2), "path": None,
                        "error": {"code": error.code if not local or error.code in LOCAL_ERRORS or error.code in LOCAL_ERROR_CODES else "local_tts_error",
                                  "category": "local_tts" if local else error.category,
                                  "message": LOCAL_ERRORS.get(error.code, LOCAL_ERROR_MESSAGE) if local else str(error)}}
    except Exception:
        record[mode] = {"mode": mode, "model": record['tts_model'], "voice": record['voice'],
                        "latency_ms": round((time.perf_counter() - start) * 1000, 2), "path": None,
                        "error": {"code": "local_tts_error" if _is_local(record) else "tts_error",
                                  "message": LOCAL_ERROR_MESSAGE if _is_local(record) else "음성 생성에 실패했습니다."}}
    if stages:
        record[mode]["server_stages_ms"] = _public_server_stages(stages)
    return record[mode]


def respond_ui(message_text, history, state, tts_enabled=False, autoplay=False, test_case_id="", tts_backend="gemini"):
    state = dict(state or new_session())
    if tts_backend not in {"gemini", "fixed", "emotion"}:
        gr.Warning("음성 모드를 확인해주세요.")
        return
    token = begin_request(state)
    if token is None:
        return  # Duplicate submission while this session is generating.
    start = time.perf_counter()
    state["tts_backend"] = tts_backend
    try:
        # Clear old audio immediately. Reset stays enabled and invalidates this token.
        yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(), {}, state,
               "응답 생성 중…", gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=True), None, "대사를 생각하고 있어요…", None, None, {}, gr.update(interactive=False))
        chat, asset, emotion, intensity, debug, state, text, status = respond(message_text, history, state, token)
        if not is_current(state, token):
            return
        if debug.get("error"):
            failure = {"turn_id": uuid.uuid4().hex, "test_case_id": test_case_id,
                       "created_at": datetime.now(timezone.utc).isoformat(), "mode": LLM.mode,
                       "user_input": message_text, "llm_model": LLM.model,
                       "tts_backend": tts_backend,
                       "tts_provider": TTS.provider if tts_backend == "gemini" else "qwen3-local",
                       "tts_model": TTS.model if tts_backend == "gemini" else None,
                       "voice": TTS.voice if tts_backend == "gemini" else None,
                       "llm_latency_ms": debug.get("llm_latency_ms"), "error": debug["error"],
                       "structured_output": None, "baseline": None, "proposed": None}
            _local_debug(debug, failure)
            debug["server_stages_ms"] = {"handler_pre_persist_ms": round((time.perf_counter() - start) * 1000, 2)}
            failure["server_stages_ms"] = dict(debug["server_stages_ms"])
            _persist(failure, debug)
            debug["server_stages_ms"]["handler_final_yield_ms"] = round((time.perf_counter() - start) * 1000, 2)
            yield (chat, asset, emotion, intensity, debug, state, status,
                   gr.update(value=text or "", interactive=True), gr.update(interactive=True), gr.update(interactive=True),
                   None, "음성 생성 안 함 · 대화 오류", None, None, {}, gr.update(interactive=False))
            return
        response = CharacterResponse.model_validate(debug["structured_output"])
        record = _record(message_text, response, debug, test_case_id, tts_backend)
        state["last_turn"] = record
        _local_debug(debug, record)
        debug["tts_latency_ms"] = None
        debug["tts_status"] = "generating" if tts_enabled else "disabled"
        # This yield is sent BEFORE any TTS request: text/image never wait for audio.
        debug["server_stages_ms"] = {"handler_text_image_yield_ms": round((time.perf_counter() - start) * 1000, 2)}
        record["server_stages_ms"] = dict(debug["server_stages_ms"])
        yield (chat, asset, emotion, intensity, debug, state,
               "대사 도착 · 음성 생성 중…" if tts_enabled else "응답 완료 · TTS 비활성화",
               gr.update(value="", interactive=not tts_enabled), gr.update(interactive=not tts_enabled),
               gr.update(interactive=True), None, "음성 생성 중…" if tts_enabled else "음성 꺼짐",
               None, None, _public_record(record), gr.update(interactive=not tts_enabled))
        if not is_current(state, token):
            return
        audio = _generate_audio(record, "proposed") if tts_enabled else None
        record["end_to_end_latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        # Legacy end_to_end ends at audio readiness, before persistence. These
        # elapsed server-handler timestamps exclude Gradio/browser delivery/play.
        debug["server_stages_ms"]["handler_audio_ready_ms"] = record["end_to_end_latency_ms"]
        if not is_current(state, token):
            record["cancelled_before_playback"] = True
            debug["server_stages_ms"]["handler_pre_persist_ms"] = round((time.perf_counter() - start) * 1000, 2)
            record["server_stages_ms"] = dict(debug["server_stages_ms"])
            _persist(record, debug)
            return
        debug.update(tts_latency_ms=audio["latency_ms"] if audio else None,
                     end_to_end_latency_ms=record["end_to_end_latency_ms"],
                     total_latency_ms=record["end_to_end_latency_ms"],
                     tts_status="error" if audio and audio.get("error") else ("complete" if audio else "disabled"))
        if audio and audio.get("error"):
            debug["tts_error"] = audio["error"]
        _local_debug(debug, record)
        debug["server_stages_ms"]["handler_pre_persist_ms"] = round((time.perf_counter() - start) * 1000, 2)
        record["server_stages_ms"] = dict(debug["server_stages_ms"])
        _persist(record, debug)
        path = audio.get("path") if audio else None
        speech_status = ("음성 준비 완료 · 재생 버튼으로 다시 듣기" if path else "음성 꺼짐")
        if audio and audio.get("simulated"):
            speech_status = "MOCK 검증음 · 합성 음성이 아닙니다"
        if audio and audio.get("error"):
            speech_status = "TTS 오류: " + audio["error"]["message"]
        debug["server_stages_ms"]["handler_final_yield_ms"] = round((time.perf_counter() - start) * 1000, 2)
        yield (chat, asset, emotion, intensity, debug, state,
               "응답 완료" if not audio or not audio.get("error") else "대화 완료 · 음성 생성 실패",
               gr.update(value="", interactive=True), gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value=path, autoplay=bool(autoplay and path)), speech_status,
               None, path, _public_record(record), gr.update(interactive=True))
    finally:
        finish_request(state, token)


def reset_ui(state):
    chat, asset, emotion, intensity, debug, state, text, status = reset(state)
    return (chat, asset, emotion, intensity, debug, state, status,
            gr.update(value=text, interactive=True), gr.update(interactive=True), gr.update(interactive=True),
            None, "음성 대기", None, None, {}, gr.update(interactive=False))


def _ui_audio_roots():
    # Only already-generated outputs/cache, NEVER references or the private root.
    return [AUDIO_DIR, _private_root() / 'processed' / 'gradio']


def conversation_ui(message_text, history, state, *options):
    """Presentation adapter; provider, memory, token, timing and safety unchanged."""
    for output in respond_ui(message_text, plain_history(history), state, *options):
        values = list(output)
        if isinstance(values[0], list) and isinstance(values[5], dict):
            current = values[5]
            record = current.get('last_turn') or {}
            if (record.get('proposed') or {}).get('path'):
                remember_clip(current, values[0], record, _ui_audio_roots())
            values[0] = render_history(values[0], current, _ui_audio_roots())
        yield tuple(values)


def toggle_mute(enabled):
    # Checkbox remains the sole TTS-generation input. Turning it off does not
    # cancel a dispatched provider call; the client immediately pauses playback.
    enabled = not bool(enabled)
    return enabled, gr.update(value='음성 켜짐' if enabled else '음소거')


def mute_label(enabled):
    return gr.update(value='음성 켜짐' if enabled else '음소거')


def compare_ui(state, test_case_id=""):
    state = dict(state or new_session())
    record = dict(state.get("last_turn") or {})
    if not record:
        gr.Warning("먼저 송이와 대화해주세요.")
        return
    token = begin_request(state)
    if token is None:
        return
    try:
        yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), state,
               "비교 음성 생성 중…", gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=True), None, "동일 대사·모델·Voice 비교 중…",
               None, None, _public_record(record), gr.update(interactive=False))
        if not _is_local(record) and record["tts_model"] != TTS.model:
            gr.Warning("모델/Voice 설정이 바뀌었습니다. 새 대화 응답으로 비교해주세요.")
            yield reset_ui(state)
            return
        record["test_case_id"] = test_case_id
        for condition in ("proposed", "baseline"):
            if not is_current(state, token):
                return
            # Do not regenerate a successful existing sample, preserving fairness and quota.
            if not (record.get(condition) or {}).get("path"):
                _generate_audio(record, condition)
                if record[condition].get("error"):
                    # In particular stop on auth/quota failures; no second failing request.
                    break
        if not is_current(state, token):
            record["cancelled_before_playback"] = True
            _persist(record, {})
            return
        state["last_turn"] = record
        debug = {"mode": LLM.mode, "llm_model": record["llm_model"], "tts_provider": record.get("tts_provider", TTS.provider),
                 "llm_provider": "mock" if LLM.mode == "mock" else "google-genai",
                 "tts_model": record['tts_model'], "voice": record['voice'], "comparison": _public_record(record),
                 "emotion": record["emotion"], "intensity": record["intensity"],
                 "voice_style": record["voice_style"], "image_asset": record["image_asset"],
                 "llm_latency_ms": record["llm_latency_ms"],
                 "tts_latency_ms": (record.get("proposed") or {}).get("latency_ms"),
                 "end_to_end_latency_ms": record.get("end_to_end_latency_ms"),
                 "structured_output": {key: record[key] for key in ("dialogue", "emotion", "intensity", "voice_style")}}
        _local_debug(debug, record)
        _persist(record, debug)
        baseline, proposed = record.get("baseline") or {}, record.get("proposed") or {}
        errors = [item["error"]["message"] for item in (baseline, proposed) if item.get("error")]
        yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(), debug, state,
               "비교 완료" if not errors else "비교 오류: " + " / ".join(errors),
               gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value=proposed.get("path"), autoplay=False), "비교 플레이어에서 각각 재생해주세요.",
               baseline.get("path"), proposed.get("path"), _public_record(record), gr.update(interactive=True))
    finally:
        finish_request(state, token)


CSS = (ROOT_DIR / 'ui/theme.css').read_text(encoding='utf-8')
UI_JS = (ROOT_DIR / 'ui/interactions.js').read_text(encoding='utf-8')
_avatar = ASSET_DIR / 'neutral.webp'
AVATAR_URI = ('data:image/webp;base64,' + base64.b64encode(_avatar.read_bytes()).decode('ascii')) if _avatar.is_file() else ''
_name = html.escape(PROFILE['name'])
_connection = 'MOCK · 오프라인' if MOCK_MODE else 'LIVE · 연결됨'
with gr.Blocks(css=CSS, js=UI_JS, theme=gr.themes.Base(
        primary_hue='slate', font=['Segoe UI', 'Malgun Gothic', 'Apple SD Gothic Neo', 'sans-serif'],
        font_mono=['Consolas', 'Courier New', 'monospace']),
               title='SONG2 · 송이', analytics_enabled=False) as demo:
    session = gr.State(new_session, time_to_live=3600, delete_callback=forget_session)
    gr.HTML(f'''<header id="service-header"><a class="song2-brand" href="#" aria-label="SONG2 홈">SONG<span>2</span></a>
      <span class="brand-subtitle">Personalized Multimodal Character AI</span>
      <div class="service-tools"><span class="connection-badge"><i></i>{_connection}</span>
      <button id="settings-button" type="button" aria-label="목소리 설정" title="목소리 설정">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M9.5 3h5l.6 2.3 2 .9 2.1-.6 2.5 4.3-1.6 1.8v2.3l1.6 1.7-2.5 4.3-2.2-.6-1.9 1-.6 2.1h-5l-.6-2.2-2-1-2.1.7-2.5-4.3L4 13.9v-2.3L2.4 9.9l2.5-4.3 2.2.6 1.8-.9z" transform="translate(0 -1) scale(1 .99)"/><circle cx="12" cy="11.5" r="3"/></svg></button></div></header>''', elem_id='service-header-wrap', padding=False)
    with gr.Tabs(elem_id='main-tabs'):
        with gr.Tab('대화', id='chat', elem_id='chat-tab'):
            with gr.Row(elem_id='chat-layout'):
                with gr.Column(scale=38, min_width=260, elem_id='character-stage'):
                    image = gr.Image(value=str(ASSET_DIR / 'neutral.webp') if not ASSET_ERRORS else None,
                                     label=PROFILE['name'], type='filepath', interactive=False,
                                     show_label=False, show_download_button=False,
                                     show_share_button=False, show_fullscreen_button=False, elem_id='character-image')
                    gr.HTML(f'<div class="profile-name">{_name}<span>26세</span></div><p>음악과 산책, 그리고 친구의 이야기를 좋아해.</p><div class="profile-tags"><span>음악</span><span>산책</span><span>웹툰</span></div>', elem_id='character-caption', padding=False)
                with gr.Column(scale=62, min_width=320, elem_id='conversation-column'):
                    with gr.Group(elem_id='dialogue-surface'):
                        with gr.Row(elem_id='chat-header'):
                            gr.HTML(f'<div class="chat-identity"><span class="avatar"><img src="{AVATAR_URI}" alt="송이 프로필"></span><div><strong>{_name}</strong><span>친구 · 대화 가능</span></div></div>', elem_id='chat-identity', padding=False)
                            mute = gr.Button('음성 켜짐' if TTS_ENABLED else '음소거', size='sm', min_width=44, scale=0, elem_id='mute-button')
                            clear = gr.Button('새 대화', size='sm', min_width=68, scale=0, elem_id='clear-button')
                        chatbot = gr.Chatbot(type='messages', label='대화', show_label=False, autoscroll=True,
                            render_markdown=False, allow_tags=False, height=None, min_height=180,
                            avatar_images=(None, str(_avatar) if _avatar.is_file() else None),
                            show_copy_button=False, show_share_button=False, feedback_options=[],
                            allow_file_downloads=False, layout='bubble', elem_id='chat-history',
                            placeholder='<div class="empty-chat"><strong>송이</strong><p>메시지를 보내 대화를 시작하세요.</p></div>')
                        gr.HTML('<button id="jump-latest" type="button" hidden>최신 메시지 ↓</button><div id="typing-indicator" hidden aria-label="송이가 답변을 작성 중"><span></span><span></span><span></span></div>', elem_id='chat-helpers', padding=False)
                        with gr.Group(elem_id='latest-audio-group'):
                            audio_player = gr.Audio(label='송이의 한마디 · 다시 듣기', show_label=False, type='filepath', interactive=False,
                                autoplay=AUDIO_AUTOPLAY, show_download_button=False, show_share_button=False,
                                waveform_options={'show_recording_waveform': False}, elem_id='songi-audio')
                            voice_status = gr.Markdown('음성 대기', elem_id='voice-status', elem_classes=['voice-status'])
                        with gr.Row(elem_id='message-row'):
                            message = gr.Textbox(label='메시지', show_label=False, container=False,
                                                 placeholder='메시지를 입력하세요.', lines=1, max_lines=4,
                                                 scale=8, elem_id='message-input')
                            send = gr.Button('↑', variant='primary', scale=0, min_width=44, elem_id='send-button')
                        status = gr.Markdown(READY_STATUS, elem_id='conversation-status')
        with gr.Tab('목소리', id='voice', elem_id='voice-panel'):
            gr.Markdown('## 목소리\n대화에 사용할 음성과 재생 방식을 설정합니다.', elem_classes=['panel-heading'])
            with gr.Group(elem_id='voice-settings'):
                tts_backend = gr.Dropdown(choices=list(TTS_BACKENDS), value='gemini', label='음성 모드')
                with gr.Row():
                    tts_toggle = gr.Checkbox(value=TTS_ENABLED, label='TTS 활성화', container=False, elem_id='tts-enabled')
                    autoplay_toggle = gr.Checkbox(value=AUDIO_AUTOPLAY, label='자동 음성 재생', container=False, elem_id='autoplay-enabled')
            gr.Markdown('### 송이에게 어울리는 목소리 찾기\n같은 한국어 대사·TTS 모델·발화 스타일로 Voice만 비교합니다. '
                        '성인 여성 캐릭터의 청취 후보이며, 문서의 특성만으로 음색 적합성을 보장하지 않습니다. '
                        '[공식 Voice 목록](https://aistudio.google.com/docs/speech-generation#prebuilt-voices)')
            preview_text = gr.Textbox(value=PREVIEW_TEXT, label='모든 후보가 읽는 같은 대사', lines=3, interactive=False)
            voice_choice = gr.Radio(choices=[(f'{name} · {description}', name) for name, description in VOICE_CANDIDATES.items()],
                                    value='Callirrhoe', label='청취 후보')
            preview_consent = gr.Checkbox(value=False, label='실제 TTS 요청 승인 · 선택 1개 최대 1회 / 전체 최대 4회 · LLM 0회',
                                          interactive=not MOCK_MODE)
            with gr.Row():
                preview_one_button = gr.Button('선택한 목소리 미리듣기 · 최대 1회')
                preview_all_button = gr.Button('후보 4개 비교 생성 · 최대 4회')
            preview_status = gr.Markdown('동일 조건의 정상 캐시가 있으면 재호출하지 않습니다. Mock은 실제 음성 대신 검증음입니다.')
            preview_players = []
            candidates = list(VOICE_CANDIDATES)
            for row in range(2):
                with gr.Row():
                    for name in candidates[row * 2:row * 2 + 2]:
                        preview_players.append(gr.Audio(label=f'{name} · {VOICE_CANDIDATES[name]}', type='filepath',
                                                        interactive=False, autoplay=False, show_download_button=False,
                                                        show_share_button=False, elem_classes=['preview-card']))
            save_voice_button = gr.Button('선택한 Voice를 프로필에 저장 · 다음 답변부터 적용', variant='primary')
            voice_save_status = gr.Markdown(f'현재 기본 Voice: **{VOICE}**. 직접 선택하기 전에는 바뀌지 않습니다. '
                                           'GEMINI_TTS_VOICE가 설정돼 있으면 프로필보다 우선합니다.')
            with gr.Accordion('Voice Preview 생성 정보', open=False):
                preview_debug = gr.JSON(label='모델 / Voice / 동일 대사 / 생성 시간 / 캐시')
        with gr.Tab('Research', elem_id='research-panel'):
            gr.Markdown('## Research\n대화 경험과 분리된 연구 도구입니다. 개인 참조 음성과 전사는 로컬에서만 처리합니다.', elem_classes=['panel-heading'])
            gr.Markdown(f'**{MODE_LABEL}** · Context 입력 예산 {CONTEXT_TOKEN_BUDGET} 추정 토큰 · 최근 {MAX_MEMORY_TURNS}개 메시지\n'
                        '로컬 추정치는 실제 Gemini 토큰 수와 다릅니다. 정량·청취 평가 점수는 측정 전까지 비워 둡니다.')
            with gr.Accordion('Research Debug Panel', open=False):
                emotion = gr.Textbox(value='neutral', label='현재 감정', interactive=False)
                intensity = gr.Slider(0, 1, value=0, label='Emotion Intensity', interactive=False)
                debug = gr.JSON(label='Models / Voice / Emotion / Context budget / Structured Output / Latencies')
            with gr.Accordion('Baseline / Proposed 비교', open=False):
                gr.Markdown('같은 대사·TTS 모델·Voice를 사용합니다. 기존 Proposed를 재사용하고 Baseline만 추가 생성합니다. '
                            'TTS를 껐다면 두 조건을 생성합니다. 버튼을 누르기 전에는 비교 호출하지 않습니다. '
                            'Local fixed는 두 조건 모두 같은 고정 참조, Local emotion은 Baseline 고정 참조 / '
                            'Proposed 감정 참조입니다. 감정 참조가 없으면 로컬 고정 참조를 사용하며 Gemini로 전환하지 않습니다. '
                            '비교는 해당 응답에 저장된 음성 모드를 사용합니다.')
                test_case_id = gr.Textbox(label='테스트 케이스 ID (선택)', max_lines=1)
                compare = gr.Button('같은 대사로 Baseline / Proposed 비교 생성', interactive=False)
                with gr.Row():
                    baseline_player = gr.Audio(label='Baseline · 대사만', type='filepath', interactive=False, autoplay=False, show_share_button=False)
                    proposed_player = gr.Audio(label='Proposed · 감정 조건 적용', type='filepath', interactive=False, autoplay=False, show_share_button=False)
                research_debug = gr.JSON(label='비교 측정 기록 · 미측정 평가 점수는 null')
            with gr.Accordion('로컬 음성 관리', open=False):
                with gr.Row():
                    preload_model_button = gr.Button('Local preload · 사전 준비', size='sm')
                    clear_cache_button = gr.Button('로컬 캐시 비우기', size='sm')
                    unload_model_button = gr.Button('로컬 모델 해제', size='sm')
                local_control_status = gr.Markdown('직접 선택한 작업만 실행합니다. Local preload는 승인된 기본 참조·모델·프롬프트만 준비하며 음성을 생성하지 않습니다. 음성 생성 중에는 실행할 수 없습니다.')
                gr.Markdown('측정은 서버 handler 기준입니다. end_to_end는 음성 준비까지, final yield는 기록 저장을 포함합니다. 저장 파일은 저장 직전까지의 측정이며 브라우저 표시·재생 시간은 측정하지 않습니다.')
            gr.HTML('<div class="research-links"><a href="http://127.0.0.1:7862/" target="_blank" rel="noopener noreferrer">음성 후보 검수 <span>↗ 7862</span></a><a href="http://127.0.0.1:7863/" target="_blank" rel="noopener noreferrer">참조 음성 비교 평가 <span>↗ 7863</span></a></div>')
    submit_outputs = [chatbot, image, emotion, intensity, debug, session, status, message, send, clear,
                      audio_player, voice_status, baseline_player, proposed_player, research_debug, compare]
    gr.on(triggers=[send.click, message.submit], fn=conversation_ui,
          inputs=[message, chatbot, session, tts_toggle, autoplay_toggle, test_case_id, tts_backend], outputs=submit_outputs,
          concurrency_limit=4, concurrency_id="conversation", trigger_mode="once",
          show_progress="hidden", api_name=False)
    compare.click(compare_ui, [session, test_case_id], submit_outputs,
                  concurrency_limit=4, concurrency_id="conversation", api_name=False)
    # Reset must not wait in the TTS queue; its new session token suppresses late audio.
    clear.click(reset_ui, [session], submit_outputs, queue=False, api_name=False)
    chatbot.clear(reset_ui, [session], submit_outputs, queue=False, api_name=False)
    mute.click(toggle_mute, [tts_toggle], [tts_toggle, mute], queue=False, api_name=False)
    tts_toggle.input(mute_label, [tts_toggle], mute, queue=False, api_name=False)
    tts_backend.input(choose_tts_backend, [tts_backend, session],
                      [session, voice_status, audio_player, baseline_player, proposed_player,
                       research_debug, compare, tts_backend], queue=False, api_name=False)
    clear_cache_button.click(clear_local_cache, [session], local_control_status, queue=False, api_name=False)
    preload_model_button.click(preload_local_model, [session], local_control_status, queue=False, api_name=False)
    unload_model_button.click(unload_local_model, [session], local_control_status, queue=False, api_name=False)
    preview_outputs = [*preview_players, preview_debug, preview_status]
    for button, handler in ((preview_one_button, preview_selected), (preview_all_button, preview_all)):
        button.click(handler, [preview_text, voice_choice, preview_consent], preview_outputs,
                     concurrency_limit=1, concurrency_id='voice-preview', trigger_mode='once', api_name=False)
    save_voice_button.click(choose_voice, [voice_choice, session],
                            [session, voice_save_status, audio_player, baseline_player, proposed_player,
                             research_debug, compare, voice_status], api_name=False)


if __name__ == "__main__":
    demo.queue().launch(server_name=HOST, server_port=PORT, share=False, show_error=False)

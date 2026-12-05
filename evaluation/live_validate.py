"""Explicit, bounded Live smoke check. No automatic retries or model changes.

Default prints readiness only (no key value). --run performs ONE LLM request
and, only on success, ONE Proposed request. --tts-only isolates ONE TTS request
using a fixed test transcript; it is not an LLM emotion experiment.
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import GEMINI_API_KEY, MOCK_MODE, RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", action="store_true")
    group.add_argument("--tts-only", action="store_true")
    group.add_argument("--model-info", action="store_true", help="One non-generative model metadata request")
    args = parser.parse_args()
    if not args.run and not args.tts_only and not args.model_info:
        print(json.dumps({"key_present": bool(GEMINI_API_KEY), "mode": "mock" if MOCK_MODE else "live", "api_calls": 0}))
        return
    if MOCK_MODE or not GEMINI_API_KEY:
        print("Live mode and a nonempty GEMINI_API_KEY in .env are required. No request sent.")
        return
    import app
    from core.schemas import CharacterResponse
    from core.tts import TTSError
    from core.research import save_record
    if args.model_info:
        import httpx
        from urllib.parse import quote
        from config import GEMINI_MODEL
        from core.llm import api_error
        start = time.perf_counter()
        report = {"turn_id": uuid.uuid4().hex, "test_case_id": "model_metadata", "mode": "live",
                  "model": GEMINI_MODEL, "generation_calls": 0, "metadata_requests": 1}
        try:
            result = httpx.get("https://generativelanguage.googleapis.com/v1beta/models/" + quote(GEMINI_MODEL, safe=""),
                               headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=15)
            report["http_status"] = result.status_code
            if result.status_code < 400:
                data = result.json()
                report["model_name"] = data.get("name")
                report["methods"] = data.get("supportedGenerationMethods")
            else:
                try:
                    details = result.json()
                except ValueError:
                    details = {}
                error = api_error(result.status_code, details)
                report["error"] = {"code": error.code, "category": error.category, "message": str(error)}
        except Exception as error:
            report["error"] = {"type": type(error).__name__, "message": "Model metadata request failed; raw exception redacted."}
        report["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
        save_record(report, RESULTS_DIR)
        print(json.dumps(report, ensure_ascii=True))
        return
    if args.tts_only:
        response = CharacterResponse(dialogue="안녕, 나는 송이야. 오늘도 네 얘기를 들을 수 있어서 좋아.",
                                     emotion="happy", intensity=0.6, voice_style="warm, gentle, friendly")
        report = {"turn_id": uuid.uuid4().hex, "test_case_id": "isolated_tts_smoke",
                  "source": "fixed_validation_transcript_not_llm", "mode": "live",
                  "llm_api_calls": 0, "tts_api_attempts": 1,
                  "structured_output": response.model_dump(mode="json"),
                  "tts_model": app.TTS.model, "voice": app.TTS.voice,
                  "subjective_scores": None, "automated_speech_metrics": None}
        start = time.perf_counter()
        try:
            report["proposed"] = app.TTS.generate(response, "proposed").to_dict()
        except TTSError as error:
            report["error"] = {"code": error.code, "category": error.category, "message": str(error)}
        report["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
        path = save_record(report, RESULTS_DIR)
        print(json.dumps(report, ensure_ascii=True))
        print("Saved: " + path.name)
    else:
        result = list(app.respond_ui("송이야, 오늘 뭐 했어?", [], app.new_session(), True, False, "live_smoke"))[-1]
        print(json.dumps({"status": result[6], "debug": result[4]}, ensure_ascii=True))


if __name__ == "__main__":
    main()

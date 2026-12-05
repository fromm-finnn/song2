import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env", override=False)
CHARACTER_DIR = ROOT_DIR / "characters" / "original"
ASSET_DIR = CHARACTER_DIR / "assets"
CHARACTER_PROFILE = CHARACTER_DIR / "profile.json"
SYSTEM_PROMPT = CHARACTER_DIR / "system_prompt.txt"
_mock_mode = os.getenv("MOCK_MODE", "true").strip().lower()
if _mock_mode not in {"true", "false"}:
    raise ValueError("MOCK_MODE must be true or false")
MOCK_MODE = _mock_mode == "true"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "1.0"))
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048"))
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
if GEMINI_THINKING_LEVEL not in {"", "low", "medium", "high"}:
    raise ValueError("GEMINI_THINKING_LEVEL must be empty, low, medium or high")
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts").strip()
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "").strip()
GEMINI_TTS_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TTS_TIMEOUT_SECONDS", "45"))
TTS_ENABLED = os.getenv("TTS_ENABLED", "true").strip().lower() == "true"
AUDIO_AUTOPLAY = os.getenv("AUDIO_AUTOPLAY", "true").strip().lower() == "true"
AUDIO_DIR = ROOT_DIR / "outputs" / "audio"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"
# These paths are only consumed by an explicit Local ZS request. Do not open
# private configuration or discover recordings while importing the app.
LOCAL_TTS_PRIVATE_ROOT = Path(os.getenv("LOCAL_TTS_PRIVATE_ROOT", "").strip() or
                              ROOT_DIR.parent / "SONGI_PRIVATE_VOICE").expanduser()
LOCAL_TTS_CONFIG_PATH = Path(os.getenv("LOCAL_TTS_CONFIG_PATH", "").strip() or
                             LOCAL_TTS_PRIVATE_ROOT / "metadata" / "config.private.json").expanduser()
LOCAL_TTS_RECORDING_ID = os.getenv("LOCAL_TTS_RECORDING_ID", "").strip()
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "4000"))
# Number of messages (user or assistant), not pairs. Default: 10 pairs.
MAX_MEMORY_TURNS = int(os.getenv("MAX_MEMORY_TURNS", "20"))
CONTEXT_TOKEN_BUDGET = int(os.getenv("CONTEXT_TOKEN_BUDGET", "8000"))
if CONTEXT_TOKEN_BUDGET < 256:
    raise ValueError("CONTEXT_TOKEN_BUDGET must be at least 256 estimated input tokens")
if MAX_MEMORY_TURNS < 2 or MAX_MEMORY_TURNS % 2:
    raise ValueError("MAX_MEMORY_TURNS must be a positive even message count (at least 2)")
if GEMINI_TIMEOUT_SECONDS <= 0 or MAX_INPUT_CHARS < 1 or GEMINI_MAX_OUTPUT_TOKENS < 1:
    raise ValueError("Timeout, input limit and output token limit must be positive")
if not GEMINI_MODEL or not 0 <= GEMINI_TEMPERATURE <= 2:
    raise ValueError("Check GEMINI_MODEL and GEMINI_TEMPERATURE (0 to 2)")
if GEMINI_TTS_TIMEOUT_SECONDS <= 0 or not GEMINI_TTS_MODEL:
    raise ValueError("Check GEMINI_TTS_MODEL and GEMINI_TTS_TIMEOUT_SECONDS")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "7860"))

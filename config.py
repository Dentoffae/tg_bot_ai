import os
from dotenv import load_dotenv

load_dotenv()

# ── Telegram ───────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "")

# ── OpenAI Chat ────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── OpenAI Image (gpt-image-1-mini) ───────────────────────────────────────────
IMAGE_MODEL: str    = os.getenv("IMAGE_MODEL", "gpt-image-1-mini")
IMAGE_SIZE: str     = os.getenv("IMAGE_SIZE", "1024x1024")
IMAGE_QUALITY: str  = os.getenv("IMAGE_QUALITY", "medium")

# ── OpenAI Sora (Video) ────────────────────────────────────────────────────────
SORA_MODEL: str       = os.getenv("SORA_MODEL", "sora-2-2025-12-08")
VIDEO_RESOLUTION: str = os.getenv("VIDEO_RESOLUTION", "1280x720")
VIDEO_DURATION: int   = int(os.getenv("VIDEO_DURATION", "5"))

# ── Память диалога ─────────────────────────────────────────────────────────────
MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))

# ── Пути к файлам ──────────────────────────────────────────────────────────────
BASE_DIR: str     = os.path.dirname(os.path.abspath(__file__))
PROMPTS_FILE: str = os.path.join(BASE_DIR, "prompts.json")
LOG_FILE: str     = os.path.join(BASE_DIR, "logs", "bot.log")

# ── Логирование ────────────────────────────────────────────────────────────────
LOG_LEVEL: str           = os.getenv("LOG_LEVEL", "INFO")
LOG_MAX_BYTES: int       = int(os.getenv("LOG_MAX_BYTES", str(5 * 1024 * 1024)))  # 5 MB
LOG_BACKUP_COUNT: int    = int(os.getenv("LOG_BACKUP_COUNT", "3"))

# ── Ценообразование (USD за 1 млн токенов) ────────────────────────────────────
# Значения можно переопределить через .env под любую модель
PRICE_INPUT_PER_1M: float         = float(os.getenv("PRICE_INPUT_PER_1M", "5.0"))
PRICE_OUTPUT_PER_1M: float        = float(os.getenv("PRICE_OUTPUT_PER_1M", "15.0"))
PRICE_IMAGE_INPUT_PER_1M: float   = float(os.getenv("PRICE_IMAGE_INPUT_PER_1M", "5.0"))
PRICE_IMAGE_OUTPUT_PER_1M: float  = float(os.getenv("PRICE_IMAGE_OUTPUT_PER_1M", "40.0"))
PRICE_VIDEO_PER_SEC: float        = float(os.getenv("PRICE_VIDEO_PER_SEC", "0.08"))

# ── Валидация обязательных переменных ─────────────────────────────────────────
if not TELEGRAM_TOKEN:
    raise ValueError("TELEGRAM_TOKEN не задан в .env")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не задан в .env")

"""
costs.py — расчёт стоимости запросов к OpenAI.

Включает:
  - получение курса USD/RUB с API Центробанка РФ (с кешированием)
  - расчёт стоимости chat-запросов по токенам
  - расчёт стоимости генерации изображений по токенам
  - расчёт стоимости видеогенерации по секундам
  - форматирование строки с итогами для вывода пользователю
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import aiohttp

import config

logger = logging.getLogger(__name__)

# ── Кеш курса ─────────────────────────────────────────────────────────────────

_rate_cache: dict = {"rate": None, "ts": 0.0}
_CACHE_TTL: float = 3600.0          # обновляем курс не чаще раза в час
_CBRF_URL: str    = "https://www.cbr.ru/scripts/XML_daily.asp"
_FALLBACK_RATE: float = 90.0        # резервный курс, если ЦБРФ недоступен


# ── Получение курса ────────────────────────────────────────────────────────────

async def get_usd_rub_rate() -> float:
    """Возвращает актуальный курс USD → RUB из API ЦБРФ. Кешируется на 1 час."""
    now = time.monotonic()
    if _rate_cache["rate"] is not None and now - _rate_cache["ts"] < _CACHE_TTL:
        return _rate_cache["rate"]

    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(_CBRF_URL) as resp:
                # ЦБРФ отдаёт XML в Windows-1251
                raw = await resp.read()
                text = raw.decode("windows-1251")

        root = ET.fromstring(text)
        for valute in root.findall("Valute"):
            if valute.findtext("CharCode") == "USD":
                nominal  = int(valute.findtext("Nominal", "1"))
                value    = float(valute.findtext("Value", "0").replace(",", "."))
                rate     = value / nominal
                _rate_cache["rate"] = rate
                _rate_cache["ts"]   = now
                logger.info("Курс USD/RUB обновлён с ЦБРФ: %.2f ₽", rate)
                return rate

        raise ValueError("Валюта USD не найдена в ответе ЦБРФ")

    except Exception as exc:
        logger.warning("Не удалось получить курс с ЦБРФ: %s. Используется резерв %.2f", exc, _FALLBACK_RATE)
        if _rate_cache["rate"] is not None:
            return _rate_cache["rate"]
        return _FALLBACK_RATE


# ── Структуры данных ───────────────────────────────────────────────────────────

@dataclass
class ChatCostInfo:
    input_tokens:  int
    output_tokens: int
    usd_cost:      float
    rub_cost:      float
    usd_rub_rate:  float


@dataclass
class ImageCostInfo:
    input_tokens:  int
    output_tokens: int
    usd_cost:      float
    rub_cost:      float
    usd_rub_rate:  float


@dataclass
class VideoCostInfo:
    duration_sec: float
    usd_cost:     float
    rub_cost:     float
    usd_rub_rate: float


# ── Расчёт стоимости ───────────────────────────────────────────────────────────

async def calc_chat_cost(input_tokens: int, output_tokens: int) -> ChatCostInfo:
    """Считает стоимость chat-запроса по числу токенов."""
    usd = (
        (input_tokens  / 1_000_000) * config.PRICE_INPUT_PER_1M
        + (output_tokens / 1_000_000) * config.PRICE_OUTPUT_PER_1M
    )
    rate = await get_usd_rub_rate()
    return ChatCostInfo(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usd_cost=usd,
        rub_cost=usd * rate,
        usd_rub_rate=rate,
    )


async def calc_image_cost(input_tokens: int, output_tokens: int) -> ImageCostInfo:
    """Считает стоимость генерации изображения (gpt-image-1-mini) по числу токенов."""
    usd = (
        (input_tokens  / 1_000_000) * config.PRICE_IMAGE_INPUT_PER_1M
        + (output_tokens / 1_000_000) * config.PRICE_IMAGE_OUTPUT_PER_1M
    )
    rate = await get_usd_rub_rate()
    return ImageCostInfo(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usd_cost=usd,
        rub_cost=usd * rate,
        usd_rub_rate=rate,
    )


async def calc_video_cost(duration_sec: float) -> VideoCostInfo:
    """Считает стоимость генерации видео (Sora) по числу секунд."""
    usd  = duration_sec * config.PRICE_VIDEO_PER_SEC
    rate = await get_usd_rub_rate()
    return VideoCostInfo(
        duration_sec=duration_sec,
        usd_cost=usd,
        rub_cost=usd * rate,
        usd_rub_rate=rate,
    )


# ── Форматирование строки для пользователя ────────────────────────────────────

def format_chat_cost(info: ChatCostInfo) -> str:
    return (
        f"<i>📊 Токены: <b>{info.input_tokens}</b> вх. / <b>{info.output_tokens}</b> исх. "
        f"| 💰 <b>${info.usd_cost:.5f}</b> ≈ <b>{info.rub_cost:.4f} ₽</b> "
        f"(курс {info.usd_rub_rate:.2f})</i>"
    )


def format_image_cost(info: ImageCostInfo) -> str:
    return (
        f"<i>🖼 Токены: <b>{info.input_tokens}</b> вх. / <b>{info.output_tokens}</b> исх. "
        f"| 💰 <b>${info.usd_cost:.5f}</b> ≈ <b>{info.rub_cost:.4f} ₽</b> "
        f"(курс {info.usd_rub_rate:.2f})</i>"
    )


def format_video_cost(info: VideoCostInfo) -> str:
    return (
        f"<i>🎬 Длительность: <b>{info.duration_sec:.0f} с</b> "
        f"| 💰 <b>${info.usd_cost:.4f}</b> ≈ <b>{info.rub_cost:.2f} ₽</b> "
        f"(курс {info.usd_rub_rate:.2f})</i>"
    )

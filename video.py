"""
video.py — генерация видео через OpenAI Sora-2.

Публичный API:
  generate_video(client, prompt) -> VideoResult

SDK openai >= 2.x:
  client.videos.create_and_poll(prompt, model, seconds, size)
    seconds: Literal["4", "8", "12"]  — допустимые длительности
    size:    Literal["1280x720", "720x1280", "1792x1024", "1024x1792"]
  Получение байтов: client.videos.download_content(video_id).content
"""

from __future__ import annotations

import logging

from openai import AsyncOpenAI

import config

logger = logging.getLogger(__name__)

# Допустимые значения параметра seconds (из SDK VideoSeconds)
_VALID_SECONDS = (4, 8, 12)


class VideoGenerationError(Exception):
    """Исключение при неудачной генерации видео."""


class VideoResult:
    """Результат генерации: байты видео и фактическая длительность."""

    def __init__(self, data: bytes, duration_sec: int) -> None:
        self.data         = data
        self.duration_sec = duration_sec


def _nearest_seconds(requested: int) -> str:
    """Возвращает ближайшее допустимое значение seconds как строку."""
    nearest = min(_VALID_SECONDS, key=lambda v: abs(v - requested))
    return str(nearest)


async def generate_video(client: AsyncOpenAI, prompt: str) -> VideoResult:
    """
    Генерирует видео через Sora-2 и возвращает VideoResult.

    Использует create_and_poll — метод сам ждёт завершения генерации,
    опрашивая статус задачи до статуса "completed" или "failed".
    """
    model      = config.SORA_MODEL
    resolution = config.VIDEO_RESOLUTION
    seconds    = _nearest_seconds(config.VIDEO_DURATION)

    logger.info(
        "Видеозапрос | модель=%s | разрешение=%s | длительность=%ss | prompt=%r",
        model, resolution, seconds, prompt[:80],
    )

    try:
        # Создаём задачу и ждём завершения (polling внутри SDK)
        video = await client.videos.create_and_poll(
            prompt=prompt,
            model=model,
            seconds=seconds,   # type: ignore[arg-type]
            size=resolution,   # type: ignore[arg-type]
        )

        if video.status == "failed":
            err = getattr(video.error, "message", str(video.error)) if video.error else "unknown"
            raise VideoGenerationError(f"Sora вернул статус failed: {err}")

        logger.info("Видео готово | id=%s | статус=%s | скачиваю...", video.id, video.status)

        # Скачиваем байты напрямую через SDK (не нужен aiohttp)
        content_response = await client.videos.download_content(video.id)
        video_bytes = content_response.content

        logger.info("Видео скачано | id=%s | размер=%.1f KB", video.id, len(video_bytes) / 1024)

        return VideoResult(data=video_bytes, duration_sec=int(seconds))

    except VideoGenerationError:
        raise
    except Exception as exc:
        logger.exception("Ошибка генерации видео: %s", exc)
        raise VideoGenerationError(str(exc)) from exc

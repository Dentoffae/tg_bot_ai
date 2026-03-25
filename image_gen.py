"""
image_gen.py — генерация изображений через OpenAI gpt-image-1-mini.

Публичный API:
  generate_image(client, prompt) -> ImageResult

SDK openai >= 2.x:
  client.images.generate(prompt, model, size, quality, n=1) -> ImagesResponse

  Параметр response_format НЕ поддерживается gpt-image-1-mini —
  изображение всегда возвращается в data[0].b64_json (base64).
  Если по какой-то причине b64_json пустой, скачиваем по data[0].url.
  ImagesResponse.usage — input_tokens / output_tokens
"""

from __future__ import annotations

import base64
import logging

import aiohttp
from openai import AsyncOpenAI

import config

logger = logging.getLogger(__name__)


class ImageGenerationError(Exception):
    """Исключение при неудачной генерации изображения."""


class ImageResult:
    """Результат генерации: байты изображения и статистика токенов."""

    def __init__(
        self,
        data: bytes,
        input_tokens: int,
        output_tokens: int,
        revised_prompt: str = "",
    ) -> None:
        self.data           = data
        self.input_tokens   = input_tokens
        self.output_tokens  = output_tokens
        self.revised_prompt = revised_prompt     # промпт после возможной правки OpenAI


async def generate_image(client: AsyncOpenAI, prompt: str) -> ImageResult:
    """
    Генерирует изображение через gpt-image-1-mini.

    Использует response_format="b64_json" — байты приходят прямо в ответе,
    без необходимости скачивать по URL.
    """
    model   = config.IMAGE_MODEL
    size    = config.IMAGE_SIZE
    quality = config.IMAGE_QUALITY

    logger.info(
        "Запрос на генерацию изображения | модель=%s | размер=%s | качество=%s | prompt=%r",
        model, size, quality, prompt[:80],
    )

    try:
        response = await client.images.generate(
            prompt=prompt,
            model=model,
            size=size,          # type: ignore[arg-type]
            quality=quality,    # type: ignore[arg-type]
            n=1,
        )

        image_data = response.data[0] if response.data else None
        if image_data is None:
            raise ImageGenerationError("API вернул пустой список изображений")

        if image_data.b64_json:
            image_bytes = base64.b64decode(image_data.b64_json)
        elif image_data.url:
            logger.info("b64_json пуст, скачиваю по URL: %s", image_data.url[:60])
            async with aiohttp.ClientSession() as session:
                async with session.get(image_data.url) as resp:
                    if resp.status != 200:
                        raise ImageGenerationError(f"Не удалось скачать изображение: HTTP {resp.status}")
                    image_bytes = await resp.read()
        else:
            raise ImageGenerationError("API не вернул ни b64_json, ни url")

        input_tokens  = response.usage.input_tokens  if response.usage else 0
        output_tokens = response.usage.output_tokens if response.usage else 0

        logger.info(
            "Изображение сгенерировано | размер=%.1f KB | вх.токены=%d | исх.токены=%d",
            len(image_bytes) / 1024, input_tokens, output_tokens,
        )

        return ImageResult(
            data=image_bytes,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            revised_prompt=image_data.revised_prompt or "",
        )

    except ImageGenerationError:
        raise
    except Exception as exc:
        logger.exception("Ошибка генерации изображения: %s", exc)
        raise ImageGenerationError(str(exc)) from exc

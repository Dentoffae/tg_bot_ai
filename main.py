"""
main.py — точка входа Telegram-бота.

Структура проекта:
  ├── config.py       — переменные окружения
  ├── memory.py       — история диалогов и режимы
  ├── costs.py        — расчёт стоимости (токены + ЦБРФ)
  ├── video.py        — генерация видео через Sora-2
  ├── prompts.json    — системные промпты
  └── main.py         — хэндлеры, FSM, запуск
"""

from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from openai import AsyncOpenAI

import config
import costs
import memory
from image_gen import ImageGenerationError, generate_image
from video import VideoGenerationError, generate_video


# ══════════════════════════════════════════════════════════════════════════════
# Настройка логирования
# ══════════════════════════════════════════════════════════════════════════════

def _setup_logging() -> None:
    """Настраивает вывод логов в консоль и ротируемый файл."""
    os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    # Консоль
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    console_handler.setLevel(level)

    # Файл с ротацией (max 5 MB × 3 файла)
    file_handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(console_handler)
    root.addHandler(file_handler)


_setup_logging()
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Инициализация клиентов
# ══════════════════════════════════════════════════════════════════════════════

bot           = Bot(token=config.TELEGRAM_TOKEN)
dp            = Dispatcher(storage=MemoryStorage())
openai_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)


# ══════════════════════════════════════════════════════════════════════════════
# Загрузка промптов
# ══════════════════════════════════════════════════════════════════════════════

def _load_prompts() -> dict:
    with open(config.PROMPTS_FILE, encoding="utf-8") as f:
        return json.load(f)


PROMPTS_DATA: dict       = _load_prompts()
DEFAULT_MODE: str        = PROMPTS_DATA["default_prompt"]
PROMPTS: dict[str, dict] = PROMPTS_DATA["prompts"]


# ══════════════════════════════════════════════════════════════════════════════
# FSM — состояния для генерации изображений и видео
# ══════════════════════════════════════════════════════════════════════════════

class ImageStates(StatesGroup):
    waiting_for_prompt = State()


class VideoStates(StatesGroup):
    waiting_for_prompt = State()


# ══════════════════════════════════════════════════════════════════════════════
# Вспомогательные функции
# ══════════════════════════════════════════════════════════════════════════════

def _build_mode_keyboard() -> InlineKeyboardMarkup:
    """Инлайн-клавиатура со списком доступных режимов."""
    buttons = [
        [InlineKeyboardButton(
            text=f"{data['name']} — {data['description']}",
            callback_data=f"mode:{key}",
        )]
        for key, data in PROMPTS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def _user_tag(message: Message) -> str:
    """Возвращает читаемый идентификатор пользователя для логов."""
    u = message.from_user
    if u is None:
        return f"chat={message.chat.id}"
    tag = f"id={u.id}"
    if u.username:
        tag += f" @{u.username}"
    return tag


async def _ask_openai(chat_id: int, user_text: str) -> tuple[str, int, int]:
    """
    Отправляет сообщение в OpenAI с историей диалога.

    Возвращает (ответ, input_tokens, output_tokens).
    """
    memory.add_message(chat_id, "user", user_text, DEFAULT_MODE)

    mode_key   = memory.get_mode(chat_id, DEFAULT_MODE)
    mode_data  = PROMPTS.get(mode_key, PROMPTS[DEFAULT_MODE])
    system_msg = {"role": "system", "content": mode_data["system_prompt"]}
    history    = memory.get_history(chat_id, DEFAULT_MODE)

    logger.debug(
        "OpenAI запрос | chat=%d | режим=%s | сообщений в истории=%d",
        chat_id, mode_key, len(history),
    )

    response = await openai_client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[system_msg, *history],
    )

    reply        = response.choices[0].message.content or ""
    input_toks   = response.usage.prompt_tokens
    output_toks  = response.usage.completion_tokens

    memory.add_message(chat_id, "assistant", reply, DEFAULT_MODE)

    logger.info(
        "OpenAI ответ | chat=%d | вх.токены=%d | исх.токены=%d | длина_ответа=%d",
        chat_id, input_toks, output_toks, len(reply),
    )
    return reply, input_toks, output_toks


# ══════════════════════════════════════════════════════════════════════════════
# Хэндлеры — общие команды
# ══════════════════════════════════════════════════════════════════════════════

@dp.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    mode_key  = memory.get_mode(message.chat.id, DEFAULT_MODE)
    mode_name = PROMPTS.get(mode_key, PROMPTS[DEFAULT_MODE])["name"]

    logger.info("Команда /start | %s", _user_tag(message))

    await message.answer(
        f"Привет, <b>{message.from_user.first_name}</b>! 👋\n\n"
        f"Я — AI-ассистент на базе <b>{config.OPENAI_MODEL}</b>.\n"
        f"Текущий режим: <b>{mode_name}</b>\n\n"
        "Команды:\n"
        "  /mode — выбрать режим\n"
        "  /reset — очистить историю диалога\n"
        f"  /image — сгенерировать изображение ({config.IMAGE_MODEL})\n"
        f"  /video — сгенерировать видео ({config.SORA_MODEL})\n"
        "  /help — справка",
        parse_mode="HTML",
    )


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    logger.info("Команда /help | %s", _user_tag(message))
    await message.answer(
        "<b>Справка</b>\n\n"
        "/start — начать заново\n"
        "/mode — переключить режим работы бота\n"
        "/reset — очистить память диалога\n"
        f"/image — сгенерировать изображение ({config.IMAGE_MODEL})\n"
        f"/video — сгенерировать видео ({config.SORA_MODEL})\n"
        "/help — эта справка\n\n"
        "Просто напишите любое сообщение — и я отвечу 🙂",
        parse_mode="HTML",
    )


@dp.message(Command("mode"))
async def cmd_mode(message: Message) -> None:
    current_key  = memory.get_mode(message.chat.id, DEFAULT_MODE)
    current_name = PROMPTS.get(current_key, PROMPTS[DEFAULT_MODE])["name"]

    logger.info("Команда /mode | %s | текущий режим=%s", _user_tag(message), current_key)

    await message.answer(
        f"Текущий режим: <b>{current_name}</b>\n\nВыберите новый режим:",
        reply_markup=_build_mode_keyboard(),
        parse_mode="HTML",
    )


@dp.callback_query(F.data.startswith("mode:"))
async def callback_mode(call: CallbackQuery) -> None:
    mode_key = call.data.split(":", 1)[1]

    if mode_key not in PROMPTS:
        await call.answer("Режим не найден.", show_alert=True)
        return

    memory.set_mode(call.message.chat.id, mode_key, DEFAULT_MODE)
    mode_name = PROMPTS[mode_key]["name"]

    logger.info(
        "Режим переключён | chat=%d | новый=%s",
        call.message.chat.id, mode_key,
    )

    await call.message.edit_text(
        f"Режим переключён на: <b>{mode_name}</b>\n"
        f"<i>{PROMPTS[mode_key]['description']}</i>",
        parse_mode="HTML",
    )
    await call.answer()


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    memory.reset(message.chat.id, DEFAULT_MODE)
    logger.info("История очищена | %s", _user_tag(message))
    await message.answer("История диалога очищена. Начнём с чистого листа! 🗑️")


# ══════════════════════════════════════════════════════════════════════════════
# Хэндлеры — генерация изображений (FSM)
# ══════════════════════════════════════════════════════════════════════════════

@dp.message(Command("image"))
async def cmd_image(message: Message, state: FSMContext) -> None:
    """Запускает ветку генерации изображения — запрашивает промпт у пользователя."""
    logger.info("Команда /image | %s", _user_tag(message))
    await state.set_state(ImageStates.waiting_for_prompt)
    await message.answer(
        f"🖼 <b>Генерация изображения</b> (модель: <code>{config.IMAGE_MODEL}</code>)\n\n"
        f"Размер: <b>{config.IMAGE_SIZE}</b> | Качество: <b>{config.IMAGE_QUALITY}</b>\n\n"
        "Опишите изображение, которое хотите получить.\n"
        "<i>Пример: «Космическая станция над ночной Землёй, детальная иллюстрация»</i>\n\n"
        "Отправьте /cancel, чтобы отменить.",
        parse_mode="HTML",
    )


@dp.message(Command("cancel"), ImageStates.waiting_for_prompt)
async def cmd_cancel_image(message: Message, state: FSMContext) -> None:
    await state.clear()
    logger.info("Генерация изображения отменена | %s", _user_tag(message))
    await message.answer("Генерация изображения отменена.")


@dp.message(ImageStates.waiting_for_prompt)
async def handle_image_prompt(message: Message, state: FSMContext) -> None:
    """Получает промпт, генерирует изображение и отправляет пользователю."""
    prompt = message.text or ""
    if not prompt.strip():
        await message.answer("Пожалуйста, отправьте текстовое описание изображения.")
        return

    await state.clear()
    logger.info(
        "Изображение-запрос | %s | промпт=%r",
        _user_tag(message), prompt[:80],
    )

    wait_msg = await message.answer(
        "⏳ Генерирую изображение...",
        parse_mode="HTML",
    )

    try:
        await bot.send_chat_action(message.chat.id, "upload_photo")
        result = await generate_image(openai_client, prompt)

        photo_file = BufferedInputFile(result.data, filename="image.png")
        caption = f"🖼 <b>Готово!</b>\n<i>{prompt[:120]}</i>"
        if result.revised_prompt and result.revised_prompt != prompt:
            caption += f"\n\n<b>Уточнённый промпт:</b>\n<i>{result.revised_prompt[:200]}</i>"

        await message.answer_photo(photo_file, caption=caption, parse_mode="HTML")

        cost_info = await costs.calc_image_cost(result.input_tokens, result.output_tokens)
        await message.answer(costs.format_image_cost(cost_info), parse_mode="HTML")

        logger.info(
            "Изображение отправлено | chat=%d | размер=%.1f KB | вх=%d / исх=%d токенов | $%.5f / %.4f₽",
            message.chat.id,
            len(result.data) / 1024,
            result.input_tokens,
            result.output_tokens,
            cost_info.usd_cost,
            cost_info.rub_cost,
        )

    except ImageGenerationError as exc:
        logger.error("Ошибка генерации изображения | chat=%d | %s", message.chat.id, exc)
        await message.answer(
            f"❌ Не удалось сгенерировать изображение:\n<code>{exc}</code>",
            parse_mode="HTML",
        )
    except Exception:
        logger.exception("Неожиданная ошибка генерации изображения | chat=%d", message.chat.id)
        await message.answer("❌ Произошла непредвиденная ошибка. Попробуйте позже.")
    finally:
        await wait_msg.delete()


# ══════════════════════════════════════════════════════════════════════════════
# Хэндлеры — генерация видео (FSM)
# ══════════════════════════════════════════════════════════════════════════════

@dp.message(Command("video"))
async def cmd_video(message: Message, state: FSMContext) -> None:
    """Запускает ветку генерации видео — запрашивает промпт у пользователя."""
    logger.info("Команда /video | %s", _user_tag(message))
    await state.set_state(VideoStates.waiting_for_prompt)
    await message.answer(
        f"🎬 <b>Генерация видео</b> (модель: <code>{config.SORA_MODEL}</code>)\n\n"
        f"Разрешение: <b>{config.VIDEO_RESOLUTION}</b> | "
        f"Длительность: <b>{config.VIDEO_DURATION} сек</b>\n\n"
        "Опишите, что должно быть в видео.\n"
        "<i>Пример: «Закат над океаном, волны бьются о скалы, замедленная съёмка»</i>\n\n"
        "Отправьте /cancel, чтобы отменить.",
        parse_mode="HTML",
    )


@dp.message(Command("cancel"), VideoStates.waiting_for_prompt)
async def cmd_cancel_video(message: Message, state: FSMContext) -> None:
    await state.clear()
    logger.info("Генерация видео отменена | %s", _user_tag(message))
    await message.answer("Генерация видео отменена.")


@dp.message(VideoStates.waiting_for_prompt)
async def handle_video_prompt(message: Message, state: FSMContext) -> None:
    """Получает промпт, генерирует видео через Sora и отправляет пользователю."""
    prompt = message.text or ""
    if not prompt.strip():
        await message.answer("Пожалуйста, отправьте текстовое описание видео.")
        return

    await state.clear()
    logger.info(
        "Видеозапрос | %s | промпт=%r",
        _user_tag(message), prompt[:80],
    )

    wait_msg = await message.answer(
        "⏳ Генерирую видео, это может занять несколько минут...\n"
        f"<i>Промпт: {prompt[:100]}</i>",
        parse_mode="HTML",
    )

    try:
        await bot.send_chat_action(message.chat.id, "upload_video")
        result = await generate_video(openai_client, prompt)

        video_file = BufferedInputFile(result.data, filename="sora_video.mp4")
        await message.answer_video(
            video_file,
            caption=f"🎬 <b>Готово!</b>\n<i>{prompt[:120]}</i>",
            parse_mode="HTML",
        )

        cost_info = await costs.calc_video_cost(result.duration_sec)
        await message.answer(costs.format_video_cost(cost_info), parse_mode="HTML")

        logger.info(
            "Видео отправлено | chat=%d | размер=%.1f KB | стоимость=$%.4f / %.2f₽",
            message.chat.id,
            len(result.data) / 1024,
            cost_info.usd_cost,
            cost_info.rub_cost,
        )

    except VideoGenerationError as exc:
        logger.error("Ошибка генерации видео | chat=%d | %s", message.chat.id, exc)
        await message.answer(
            f"❌ Не удалось сгенерировать видео:\n<code>{exc}</code>",
            parse_mode="HTML",
        )
    except Exception as exc:
        logger.exception("Неожиданная ошибка генерации видео | chat=%d", message.chat.id)
        await message.answer("❌ Произошла непредвиденная ошибка. Попробуйте позже.")
    finally:
        await wait_msg.delete()


# ══════════════════════════════════════════════════════════════════════════════
# Хэндлер — обычные текстовые сообщения (chat)
# ══════════════════════════════════════════════════════════════════════════════

@dp.message(F.text)
async def handle_message(message: Message) -> None:
    """Отвечает на текстовое сообщение через OpenAI и выводит стоимость запроса."""
    user_text = message.text or ""
    logger.info(
        "Сообщение | %s | длина=%d символов",
        _user_tag(message), len(user_text),
    )

    await bot.send_chat_action(message.chat.id, "typing")

    try:
        reply, input_toks, output_toks = await _ask_openai(message.chat.id, user_text)
        await message.answer(reply)

        cost_info = await costs.calc_chat_cost(input_toks, output_toks)
        await message.answer(costs.format_chat_cost(cost_info), parse_mode="HTML")

        logger.info(
            "Ответ отправлен | chat=%d | вх=%d / исх=%d токенов | $%.5f / %.4f₽",
            message.chat.id, input_toks, output_toks,
            cost_info.usd_cost, cost_info.rub_cost,
        )

    except Exception as exc:
        logger.exception("Ошибка при запросе к OpenAI | chat=%d | %s", message.chat.id, exc)
        await message.answer(
            "❌ Произошла ошибка при обращении к AI. Попробуйте ещё раз."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Точка входа
# ══════════════════════════════════════════════════════════════════════════════

async def main() -> None:
    logger.info(
        "Бот запускается | chat=%s | image=%s | video=%s",
        config.OPENAI_MODEL, config.IMAGE_MODEL, config.SORA_MODEL,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

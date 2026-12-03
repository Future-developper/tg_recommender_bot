import os
import aiohttp
import asyncio
import sqlite3
import json
import numpy as np
from openai import OpenAI
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandObject
from aiogram.types import (
	Message,
	CallbackQuery,
	InlineKeyboardMarkup,
	InlineKeyboardButton,
)
from aiogram.exceptions import TelegramBadRequest

TOKEN = os.getenv("BOT_TOKEN")
if not TOKEN:
    raise SystemExit("Не задан BOT_TOKEN. Добавьте переменную окружения.")
NOTES_FILE = "/data/notes.txt"
AI_API_KEY = os.getenv("AI_API_KEY")
print("AI_API_KEY exists:", bool(AI_API_KEY))
print("AI_API_KEY prefix:", (AI_API_KEY or "")[:10])
DB_FILE = "/data/bot.db"
AI_URL = "https://tokenharbor.ai/v1/chat/completions"

bot = Bot(token=TOKEN)
dp = Dispatcher()

def read_notes():
	"""Читает заметки из файла в список. Если файла нет - пустой список."""
	if not os.path.exists(NOTES_FILE):
		print("Пока пусто. Напиши что-нибудь.")
		return []
	with open(NOTES_FILE, "r", encoding="utf-8") as f:
		notes = [line.strip() for line in f if line.strip()]
		return notes

def write_notes(notes):
	"""Перезаписывает файл целиком"""
	with open(NOTES_FILE, "w", encoding="utf-8") as f:
		for note in notes:
			f.write(note + "\n")

def search_notes(query: str, limit: int = 5):
    """Ищет заметки, где встречается хотя бы одно слово из запроса."""
    notes = read_notes()
    if not notes:
        return []

    # Приводим к нижнему регистру, убираем знаки препинания, режем на слова
    words = [w.strip(".,!?;:()\"'").lower() for w in query.split()]
    words = [w for w in words if len(w) > 2]  # отбрасываем «что», «как», «я»

    if not words:
        return []

    found = []
    for note in notes:
        note_lower = note.lower()        
        if any(word in note_lower for word in words):
            found.append(note)

    return found[:limit]


# Клиент ZvenoAI (ключ — из переменной окружения!)
embed_client = OpenAI(
    base_url="https://api.zveno.ai/v1",
    api_key=os.getenv("EMBEDDING_API_KEY"),
)

EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b:free"

def get_embedding(text: str):
    """Возвращает вектор для одного текста."""
    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding

def cos(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def index_notes():
    """Считает эмбеддинги для заметок, которых ещё нет в note_embeddings."""
    notes = read_notes()
    with sqlite3.connect(DB_FILE) as conn:
        existing = {row[0] for row in conn.execute("SELECT note_text FROM note_embeddings")}

    new_notes = [n for n in notes if n not in existing]
    if not new_notes:
        return 0

    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=new_notes)

    with sqlite3.connect(DB_FILE) as conn:
        for note, data in zip(new_notes, resp.data):
            conn.execute(
                "INSERT INTO note_embeddings (note_text, vector, model) VALUES (?, ?, ?)",
                (note, json.dumps(data.embedding), EMBED_MODEL)
            )
    return len(new_notes)

def semantic_search(query: str, top_n: int = 3, min_score: float = 0.1):
    """Ищет заметки по смыслу. Возвращает список (заметка, близость)."""
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            "SELECT note_text, vector FROM note_embeddings WHERE model = ?",
            (EMBED_MODEL,)
        ).fetchall()

    if not rows:
        return []

    q_vec = get_embedding(query)
    scored = [
        (note, cos(q_vec, json.loads(vec_str)))
        for note, vec_str in rows
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [(note, score) for note, score in scored[:top_n] if score >= min_score]	

def hybrid_search(query: str, top_n: int = 3, min_score: float = 0.1):
    """Объединяет поиск по словам и по смыслу, убирает дубликаты."""
    # 1. Поиск по словам (уже есть)
    by_words = search_notes(query, limit=top_n)

    # 2. Поиск по смыслу (уже есть, возвращает [(note, score), ...])
    by_semantic = semantic_search(query, top_n=top_n, min_score=min_score)
    semantic_notes = [note for note, _ in by_semantic]

    # 3. Объединяем, сохраняя порядок: сначала смысловые (они точнее),
    #    потом словарные, без повторов
    seen = set()
    result = []
    for note in semantic_notes + by_words:
        if note not in seen:
            seen.add(note)
            result.append(note)

    return result[:top_n * 2]  # максимум 6 заметок

def format_notes(notes):
	"""Один и тот же текст списка - и для /list, и для кнопки "Обновить"."""
	if not notes:
		return "Пока пусто. Напиши что-нибудь."
	return "\n".join(f"{i}. {note}" for i, note in enumerate(notes, start=1))

def init_db():
    """Создаёт таблицу, если её ещё нет."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

def init_db():
    """Создаёт таблицы, если их ещё нет."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS note_embeddings (
                note_text TEXT PRIMARY KEY,
                vector TEXT NOT NULL,
                model TEXT NOT NULL
            )
        """)

	conn.execute("""
            CREATE TABLE IF NOT EXISTS dialog_state (
        	user_id INTEGER PRIMARY KEY,
        	step INTEGER NOT NULL,
        	answers TEXT NOT NULL DEFAULT '{}'
    	    )
	""")

def save_message(user_id: int, role: str, content: str):
    """Записывает одно сообщение в историю."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            "INSERT INTO history (user_id, role, content) VALUES (?, ?, ?)",
            (user_id, role, content)
        )

import json  # если ещё не импортирован

def set_state(user_id: int, step: int, answers: dict = None):
    """Сохраняет или обновляет состояние диалога."""
    answers_json = json.dumps(answers or {}, ensure_ascii=False)
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            "INSERT INTO dialog_state (user_id, step, answers) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET step = ?, answers = ?",
            (user_id, step, answers_json, step, answers_json)
        )

def get_state(user_id: int):
    """Возвращает (step, answers) или None, если диалога нет."""
    with sqlite3.connect(DB_FILE) as conn:
        row = conn.execute(
            "SELECT step, answers FROM dialog_state WHERE user_id = ?",
            (user_id,)
        ).fetchone()
    if not row:
        return None
    return row[0], json.loads(row[1])

def clear_state(user_id: int):
    """Удаляет состояние — диалог завершён или отменён."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM dialog_state WHERE user_id = ?", (user_id,))

def get_history(user_id: int, limit: int = 10):
    """Возвращает последние N сообщений в формате, который ждёт AI."""
    with sqlite3.connect(DB_FILE) as conn:
        cur = conn.execute(
            "SELECT role, content FROM history WHERE user_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (user_id, limit)
        )
        rows = cur.fetchall()
    # rows пришли в обратном порядке (DESC) — разворачиваем
    return [{"role": role, "content": content} for role, content in reversed(rows)]

def clear_history(user_id: int):
    """Удаляет всю историю конкретного пользователя."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))

# --------------Клавиатуры-----------------

def notes_keyboard():
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🔄 Обновить", callback_data="refresh"),
                InlineKeyboardButton(text="🗑 Очистить всё", callback_data="clear_ask"),
            ]
        ]
    )

def confirm_keyboard():
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Да, удалить", callback_data="clear_yes"),
                InlineKeyboardButton(text="Отмена", callback_data="refresh"),
            ]
        ]
    )

# ----------------Команды--------------------

@dp.message(Command("start"))
async def cmd_start(message: Message):
	await message.answer(
		"Привет! Я бот-рекомендатель фильмов и книг.\n"
		"Посмотреть все - /list"
	)

@dp.message(Command("help"))
async def cmd_start(message: Message):
        await message.answer(
                "/start - знакомство с ботом.\n"
		"/list - выводит список заметок.\n"
		"/ai - задать вопрос ИИ.\n"
		"/del номер - удалить заметку по ее номеру.\n"
		"/reset - удаляет историю общения с ИИ.\n"
		"/ask - задать вопрос ИИ по своим заметкам.\n"
	)

@dp.message(Command("list"))
async def list_notes(message: Message):
	notes = read_notes()
	await message.answer(format_notes(notes), reply_markup=notes_keyboard())

@dp.message(Command("del"))
async def del_note(message: Message, command: CommandObject):
	notes = read_notes()
	if not notes:
		await message.answer("Удалять нечего - список пуст.")
		return
	# command.args - это все, что написано после /del
	arg = (command.args or "").strip()
	if not arg:
		await message.answer("Напиши номер, например: /del 3")
		return 
	if not arg.isdigit():
		await message.answer("Нужен номер цифрой, например: /del 2")
		return
	
	number = int(arg)
	if number < 1 or number > len(notes):
		await message.answer(f"Нет заметки с номером {number}. Сейчас их {len(notes)}.")
		return
	removed = notes.pop(number - 1)
	write_notes(notes)
	await message.answer(f"Удалил {removed}\nОсталось: {len(notes)}")

@dp.message(Command("ai"))
async def ai_answer(message: Message, command: CommandObject):
    question = (command.args or "").strip()
    if not question:
        await message.answer("Напиши вопрос, например: /ai что такое Python?")
        return

    user_id = message.from_user.id
    await message.answer("Думаю...")

    # Берём историю и добавляем текущий вопрос
    messages = get_history(user_id, limit=10)
    messages.append({"role": "user", "content": question})

    headers = {
        "Authorization": f"Bearer {AI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "deepseek-v4.1-flash:free",
        "messages": messages,
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                AI_URL, json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=60)
            ) as resp:
                if resp.status != 200:
                    err = await resp.text()
                    await message.answer(f"API ошибка {resp.status}: {err[:400]}")
                    return
                data = await resp.json()
                answer = data["choices"][0]["message"]["content"]
    except asyncio.TimeoutError:
        await message.answer("Тайм-аут. Попробуй ещё раз.")
        return
    except Exception as e:
        await message.answer(f"Ошибка: {type(e).__name__}: {str(e)[:300]}")
        return

    # Сохраняем и вопрос, и ответ — только после успешного вызова
    save_message(user_id, "user", question)
    save_message(user_id, "assistant", answer)

    await message.answer(answer)
	
# ---------- Обработка кнопок (НОВОЕ) ----------

@dp.callback_query(F.data == "refresh")
async def cb_refresh(callback: CallbackQuery):
    notes = read_notes()
    try:
        await callback.message.edit_text(
            format_notes(notes), reply_markup=notes_keyboard()
        )
    except TelegramBadRequest:
        # Telegram не даёт «отредактировать» сообщение в точно такой же текст
        pass
    await callback.answer("Обновлено")


@dp.callback_query(F.data == "clear_ask")
async def cb_clear_ask(callback: CallbackQuery):
    await callback.message.edit_text(
        "Точно удалить все заметки?", reply_markup=confirm_keyboard()
    )
    await callback.answer()

@dp.callback_query(F.data == "clear_yes")
async def cb_clear_yes(callback: CallbackQuery):
    write_notes([])
    await callback.message.edit_text("Список очищен. Напиши что-нибудь, чтобы добавить.")
    await callback.answer("Очищено")
	
@dp.message(Command("reset"))
async def reset_history(message: Message):
    clear_history(message.from_user.id)
    await message.answer("Историю диалога очистил. Начинаем с чистого листа.")

@dp.message(Command("ask"))
async def ask_notes(message: Message, command: CommandObject):
    query = (command.args or "").strip()
    if not query:
        await message.answer("Спроси что-нибудь про свои заметки, например:\n/ask что я писал про Python?")
        return

    found_notes = await asyncio.to_thread(hybrid_search, query)

    if not found_notes:
        await message.answer("В заметках ничего не нашлось по этому запросу.")
        return

    context = "\n".join(f"- {note}" for note in found_notes)


#    sources = "\n".join(f"- {note} (близость {score:.2f})" for note, score in found)
    # Собираем найденные заметки в один текст

    prompt = (
        "Ниже — заметки пользователя. Ответь на вопрос, опираясь ТОЛЬКО на них. "
        "Если в заметках нет ответа, так и скажи.\n\n"
        f"Заметки:\n{context}\n\n"
        f"Вопрос: {query}"
    )

    await message.answer("Ищу в заметках...")

    headers = {
        "Authorization": f"Bearer {AI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "deepseek-v4.1-flash:free",
        "messages": [{"role": "user", "content": prompt}],
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                AI_URL, json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=60)
            ) as resp:
                if resp.status != 200:
                    err = await resp.text()
                    await message.answer(f"API ошибка {resp.status}: {err[:400]}")
                    return
                data = await resp.json()
                answer = data["choices"][0]["message"]["content"]
    except asyncio.TimeoutError:
        await message.answer("Тайм-аут. Попробуй ещё раз.")
        return
    except Exception as e:
        await message.answer(f"Ошибка: {type(e).__name__}: {str(e)[:300]}")
        return

    # Показываем, на чём основан ответ — это важно для доверия
    await message.answer(f"{answer}\n\n📎 Нашёл в заметках:\n{context}")

@dp.message(Command("recommend"))
async def start_recommend(message: Message):
    user_id = message.from_user.id
    set_state(user_id, step=1, answers={})
    await message.answer(
        "Давай подберём рекомендацию. 🎬\n"
        "Шаг 1 из 3: какой жанр тебе интересен?\n"
        "(например: фэнтези, детектив, научпоп, драма)"
    )

# хендлер на любой текст (срабатывает, если не совпало с командой выше)
@dp.message()
async def save_note(message: Message):
        # игнорируем команды начанающиеся с "/"
        if message.text.startswith("/"):
                return
        # открываем файл в режиме "а" - append
        with open(NOTES_FILE, "a", encoding="utf-8") as f:
                f.write(message.text + "\n")
        await message.answer("Записал. Посмотреть все - /list")

@dp.message()
async def handle_text(message: Message):
    if not message.text:
        await message.answer("Пока я понимаю только текст.")
        return
    if message.text.startswith("/"):
        return

    user_id = message.from_user.id
    state = get_state(user_id)

    if state is None:
        # Обычный режим — сохраняем заметку
        with open(NOTES_FILE, "a", encoding="utf-8") as f:
            f.write(message.text + "\n")
        await message.answer("Записал. Посмотреть всё — /list")
        return

    # Пользователь в диалоге — обрабатываем ответ
    step, answers = state
    answers[f"step_{step}"] = message.text

    if step < 3:
        set_state(user_id, step=step + 1, answers=answers)
        next_questions = {
            2: "Шаг 2 из 3: какое настроение? (лёгкое / серьёзное / захватывающее)",
            3: "Шаг 3 из 3: фильм или книга?",
        }
        await message.answer(next_questions[step + 1])
        return

    # Шаг 3 завершён — собираем рекомендацию
    clear_state(user_id)
    await message.answer("Собираю рекомендации...")
    # Здесь будет вызов LLM — добавим на следующем вечере
    await message.answer(
        f"Готово! Ты выбрал:\n"
        f"• Жанр: {answers.get('step_1')}\n"
        f"• Настроение: {answers.get('step_2')}\n"
        f"• Формат: {answers.get('step_3')}\n\n"
        f"На следующем шаге здесь появится рекомендация от AI."
    )

async def main():
    init_db()
    count = index_notes()
    print(f"Проиндексировано новых заметок: {count}")
    with sqlite3.connect(DB_FILE) as conn:
        total = conn.execute("SELECT COUNT(*) FROM note_embeddings").fetchone()[0]
    print(f"Всего в note_embeddings: {total}")
    await dp.start_polling(bot)

if __name__ == "__main__":
	asyncio.run(main())
        


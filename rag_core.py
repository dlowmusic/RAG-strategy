import os
import json
from typing import List, Dict, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests

# (Опционально) загрузка .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ====== Embeddings / FAISS storage ======
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large")

FAISS_DIR = os.getenv("FAISS_DIR", "faiss_db")
INDEX_PATH = os.path.join(FAISS_DIR, "index.faiss")
STORE_PATH = os.path.join(FAISS_DIR, "store.json")

# ====== OpenRouter ======
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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").strip()
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "").strip()   # optional
OPENROUTER_SITE_NAME = os.getenv("OPENROUTER_SITE_NAME", "").strip() # optional
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen3-235b-a22b-2507").strip()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """Ты — ассистент, отвечающий на вопросы ТОЛЬКО на основании предоставленного контекста из документа
"Национальная стратегия развития искусственного интеллекта на период до 2030 года (с изменениями 2024 г.)".

Правила:
1) Запрещено добавлять факты, имена, даты или формулировки, которых нет в контексте.
2) Если ответа нет в контексте, напиши ровно:
"В представленных фрагментах документа нет информации для ответа на этот вопрос."
3) Если в контексте есть номера страниц (метаданные), укажи их в ответе в виде: (стр. X).
4) Не используй внешние знания. Не делай предположений.
5) Отвечай кратко, по делу, на русском.
"""

_model = None
_index = None
_store = None


def _load():
    global _model, _index, _store
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)

    if _index is None:
        if not os.path.exists(INDEX_PATH) or not os.path.exists(STORE_PATH):
            raise RuntimeError(
                f"FAISS index не найден. Сначала запусти: python ingest.py\n"
                f"Ожидаю файлы:\n- {INDEX_PATH}\n- {STORE_PATH}"
            )
        _index = faiss.read_index(INDEX_PATH)
        with open(STORE_PATH, "r", encoding="utf-8") as f:
            _store = json.load(f)


def retrieve(query: str, k: int = 5) -> List[Dict]:
    _load()

    q_emb = _model.encode([f"query: {query}"], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype="float32")

    scores, ids = _index.search(q_emb, k)

    contexts = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        item = _store[idx]
        contexts.append(
            {
                "id": item["id"],
                "text": item["text"],
                "meta": item.get("meta", {}),
                "score": float(score),
            }
        )
    return contexts


def build_user_prompt(question: str, contexts: List[Dict]) -> str:
    blocks = []
    for i, c in enumerate(contexts, 1):
        page = (c.get("meta") or {}).get("start_page")
        header = f"[Фрагмент {i} | стр. {page}]" if page else f"[Фрагмент {i}]"
        blocks.append(f"{header}\n{c['text']}")
    ctx = "\n\n".join(blocks)

    return f"""Контекст:
{ctx}

Вопрос:
{question}

Инструкция: ответь строго по контексту. Если ответа в контексте нет — откажись по шаблону.
"""


def generate_openrouter(system_prompt: str, user_prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        return (
            "Не задан OPENROUTER_API_KEY.\n"
            "Задай его в PowerShell: $env:OPENROUTER_API_KEY=\"...\"\n"
            "или в .env файле."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    # Optional headers (можно оставить пустыми)
    if OPENROUTER_SITE_URL:
        headers["HTTP-Referer"] = OPENROUTER_SITE_URL
    if OPENROUTER_SITE_NAME:
        headers["X-OpenRouter-Title"] = OPENROUTER_SITE_NAME

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
    }

    r = requests.post(OPENROUTER_URL, headers=headers, data=json.dumps(payload), timeout=60)
    if r.status_code != 200:
        return f"OpenRouter error {r.status_code}: {r.text}"

    data = r.json()
    return (data["choices"][0]["message"]["content"] or "").strip()


def answer_question(question: str, k: int = 5) -> Tuple[str, List[Dict]]:
    contexts = retrieve(question, k=k)
    user_prompt = build_user_prompt(question, contexts)
    answer = generate_openrouter(SYSTEM_PROMPT, user_prompt)
    return answer, contexts
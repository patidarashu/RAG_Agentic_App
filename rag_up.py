
import requests
import numpy as np
import re
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

DOCS_DIR = Path(__file__).parent / "docs"


def check_ollama():
    try:
        response = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


def embed(texts):
    response = requests.post(
        f"{OLLAMA}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts
        },
        timeout=120
    )
    response.raise_for_status()
    return np.array(response.json()["embeddings"])


def load_knowledge_base():
    chunks = []

    for file in DOCS_DIR.glob("*.md"):
        text = file.read_text(encoding="utf-8")

        sections = re.split(
            r"(?m)(?=^#{1,6}\s)",
            text
        )

        for section in sections:
            section = section.strip()

            if section:
                chunks.append({
                    "source": file.name,
                    "content": section
                })

    if not chunks:
        raise ValueError("No knowledge-base content found.")

    contents = [chunk["content"] for chunk in chunks]

    vectors = embed(contents)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-10)

    return chunks, vectors


def retrieve(question, chunks, vectors, top_k=5):

    query_vector = embed([question])[0]

    query_vector = query_vector / max(
        np.linalg.norm(query_vector), 1e-10
    )

    semantic_scores = vectors @ query_vector

    question_words = set(
        re.findall(r"\w+", question.lower())
    )

    keyword_scores = []

    for chunk in chunks:
        chunk_words = set(
            re.findall(r"\w+", chunk["content"].lower())
        )

        overlap = question_words.intersection(chunk_words)

        score = len(overlap) / max(len(question_words), 1)
        keyword_scores.append(score)

    keyword_scores = np.array(keyword_scores)

    final_scores = (
        0.75 * semantic_scores +
        0.25 * keyword_scores
    )

    top_indices = np.argsort(final_scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "content": chunks[index]["content"],
            "source": chunks[index]["source"],
            "score": float(final_scores[index])
        })

    return results


def generate_answer(question, context, history=None):

    prompt = f"""
You are Ashish Patidar's personal knowledge assistant.

STRICT RULES:
1. Answer only using the provided knowledge.
2. Never invent facts or personal information.
3. Give clear and concise answers.
4. If information is missing, say exactly:
   I don't know.
5. Understand the meaning of the question.
6. Do not treat conversation history as a source of new facts.

RETRIEVED KNOWLEDGE:
{context}

PREVIOUS CONVERSATION:
{history or "No previous conversation."}

CURRENT QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "options": {
                "temperature": 0.1
            }
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]

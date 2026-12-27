
import requests
import numpy as np
import re
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"


# Generate embeddings
def embed(texts):
    r = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": texts}
    )
    r.raise_for_status()
    return np.array(r.json()["embeddings"])


# Generate LLM response
def ask_llm(prompt):
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


# Load knowledge base and split by sections
chunks = []

for file in Path("docs").glob("*.md"):
    text = file.read_text(encoding="utf-8")

    sections = re.split(r"(?m)(?=^#{1,6}\s)", text)

    for section in sections:
        section = section.strip()
        if section:
            chunks.append(section)

if not chunks:
    raise ValueError("No knowledge base content found in docs folder.")

# Generate embeddings
chunks_vectors = embed(chunks)

# Normalize embeddings
norms = np.linalg.norm(chunks_vectors, axis=1, keepdims=True)
chunks_vectors = chunks_vectors / np.maximum(norms, 1e-10)

print(f"Indexed: {len(chunks)} chunks")


# Hybrid retrieval: semantic + keyword
def retrieve(question, top_k=5):

    # Semantic similarity
    q = embed([question])[0]
    q = q / max(np.linalg.norm(q), 1e-10)

    semantic_scores = chunks_vectors @ q

    # Keyword matching
    question_words = set(re.findall(r"\w+", question.lower()))

    keyword_scores = []

    for chunk in chunks:
        chunk_words = set(re.findall(r"\w+", chunk.lower()))
        overlap = question_words.intersection(chunk_words)

        score = len(overlap) / max(len(question_words), 1)
        keyword_scores.append(score)

    keyword_scores = np.array(keyword_scores)

    # Combine scores
    final_scores = (
        0.75 * semantic_scores +
        0.25 * keyword_scores
    )

    top_indices = np.argsort(final_scores)[::-1][:top_k]

    print("\n--- Retrieved Knowledge ---")

    for i in top_indices:
        print(f"\nScore: {final_scores[i]:.3f}")
        print(chunks[i])

    return [chunks[i] for i in top_indices]


# Ask questions
while True:
    question = input("\nAsk: ")

    if question.lower() in ["exit", "quit"]:
        break

    context = "\n\n".join(retrieve(question))


    prompt = f"""
You are a personal knowledge assistant for Ashish Patidar.

RULES:
- Answer using ONLY the supplied knowledge.
- Understand the meaning of the question.
- Give direct and concise answers.
- Do not invent information.
- Do not assume anything that is not documented.
- If the answer is missing, respond exactly:
"I don't know."

KNOWLEDGE:
{context}

QUESTION:
{question}

ANSWER:
"""

    print("\nAnswer:", ask_llm(prompt))

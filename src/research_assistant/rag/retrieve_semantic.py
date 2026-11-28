import json
import math
from pathlib import Path
from research_assistant.core.config import load_config
import requests

from research_assistant.rag.document_fingerprint import file_sha256


MODEL = "embeddinggemma:300m"


def embed(texts):

    config = load_config()

    url = (
        config["ollama_url"].rstrip("/")
        + "/api/embed"
    )

    response = requests.post(
        url,
        json={
            "model": MODEL,
            "input": texts,
            "truncate": False,
            "keep_alive": "5m"
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["embeddings"]


def cosine_similarity(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def ensure_document_embeddings(
    chunks_path="results/paper_chunks.json",
    cache_path="results/paper_embeddings_retrieval.json"
):

    chunks_path = Path(chunks_path)
    cache_path = Path(cache_path)

    chunks = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    chunks_sha256 = file_sha256(chunks_path)

    cache_valid = False

    if cache_path.exists():

        try:
            cache = json.loads(
                cache_path.read_text(encoding="utf-8")
            )

            cache_valid = (
                isinstance(cache, dict)
                and cache.get("model") == MODEL
                and cache.get("chunks_sha256") == chunks_sha256
                and isinstance(cache.get("embeddings"), list)
                and len(cache["embeddings"]) == len(chunks)
            )

        except (OSError, UnicodeError, json.JSONDecodeError):
            cache_valid = False

    if cache_valid:

        print("Existing embedding cache is valid.")

        return cache["embeddings"]

    print("Generating document embeddings...")

    embeddings = []

    for start in range(0, len(chunks), 8):

        batch = chunks[start:start + 8]

        document_inputs = [
            f"title: none | text: {chunk['text']}"
            for chunk in batch
        ]

        vectors = embed(document_inputs)

        embeddings.extend(vectors)

        print(f"Embedded {len(embeddings)} chunks")

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path.write_text(
        json.dumps({
            "model": MODEL,
            "chunks_sha256": chunks_sha256,
            "embeddings": embeddings
        }),
        encoding="utf-8"
    )

    print("Embedding cache saved.")

    return embeddings


if __name__ == "__main__":

    chunks = json.loads(
        Path("results/paper_chunks.json").read_text(
            encoding="utf-8"
        )
    )

    embeddings = ensure_document_embeddings()

    question = input("\nAsk about the paper: ")

    query_input = f"task: search result | query: {question}"

    query_vector = embed([query_input])[0]

    scores = [
        cosine_similarity(query_vector, vector)
        for vector in embeddings
    ]

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: scores[i],
        reverse=True
    )

    for i in ranked[:5]:

        print(f"\nChunk {chunks[i]['chunk_id']}")
        print(f"Page: {chunks[i]['page']}")
        print(f"Similarity: {scores[i]:.4f}")
        print(f"Text: {chunks[i]['text'][:500]}")
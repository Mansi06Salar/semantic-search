import os

import faiss
import numpy as np
from google import genai


INDEX_FILE = "documents.index"
METADATA_FILE = "metadata.json"


TEST_QUERIES = [
    {
        "query": "What is the return period?",
        "expected": "30 days",
    },
    {
        "query": "How are refunds processed?",
        "expected": "refund",
    },
    {
        "query": "How long does shipping take?",
        "expected": "3 business days",
    },
    {
        "query": "What payment methods are supported?",
        "expected": "credit cards",
    },
    {
        "query": "How can I contact support?",
        "expected": "support",
    },
]


def get_embedding(client, text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )

    return np.array(
        response.embeddings[0].values,
        dtype="float32",
    )


def load_index():
    index = faiss.read_index(
        INDEX_FILE
    )

    import json

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    return index, chunks


def search(
    client,
    query,
    index,
    chunks,
    top_k,
):
    query_embedding = get_embedding(
        client,
        query,
    )

    query_embedding = np.array(
        [query_embedding],
        dtype="float32",
    )

    faiss.normalize_L2(
        query_embedding
    )

    distances, indices = index.search(
        query_embedding,
        top_k,
    )

    results = []

    for distance, index_id in zip(
        distances[0],
        indices[0],
    ):
        results.append(
            {
                "distance": float(distance),
                "text": chunks[index_id]["text"],
            }
        )

    return results


def evaluate_recall_at_k(
    client,
    index,
    chunks,
    test_queries,
    k,
):
    correct = 0

    print()
    print(f"===== Recall@{k} =====")
    print()

    for test in test_queries:
        query = test["query"]
        expected = test["expected"].lower()

        results = search(
            client,
            query,
            index,
            chunks,
            k,
        )

        retrieved_text = " ".join(
            result["text"].lower()
            for result in results
        )

        passed = expected in retrieved_text

        if passed:
            correct += 1

        status = "PASS" if passed else "FAIL"

        print(f"Query: {query}")
        print(f"Expected: {expected}")
        print(f"Result: {status}")
        print()

    recall = correct / len(test_queries)

    print(
        f"Recall@{k}: "
        f"{correct}/{len(test_queries)} "
        f"= {recall:.2f}"
    )

    return recall


def main():
    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment "
            "variable is not set."
        )

    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError(
            "documents.index not found. "
            "Run semantic_search.py --rebuild first."
        )

    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(
            "metadata.json not found. "
            "Run semantic_search.py --rebuild first."
        )

    client = genai.Client(
        api_key=api_key
    )

    index, chunks = load_index()

    print(
        f"Loaded {index.ntotal} indexed chunks."
    )

    recall_at_1 = evaluate_recall_at_k(
        client,
        index,
        chunks,
        TEST_QUERIES,
        k=1,
    )

    recall_at_3 = evaluate_recall_at_k(
        client,
        index,
        chunks,
        TEST_QUERIES,
        k=3,
    )

    print()
    print("===== Summary =====")
    print(
        f"Recall@1: {recall_at_1:.2f}"
    )
    print(
        f"Recall@3: {recall_at_3:.2f}"
    )


if __name__ == "__main__":
    main()
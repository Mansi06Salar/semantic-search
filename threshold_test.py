import os
import json

import faiss
import numpy as np

from google import genai


INDEX_FILE = "documents.index"
METADATA_FILE = "metadata.json"


TEST_QUERIES = [
    # Questions whose answers exist in our documents
    {
        "query": "What is the return period?",
        "type": "RELEVANT",
    },
    {
        "query": "How are refunds processed?",
        "type": "RELEVANT",
    },
    {
        "query": "How long does shipping take?",
        "type": "RELEVANT",
    },
    {
        "query": "What payment methods are supported?",
        "type": "RELEVANT",
    },
    {
        "query": "How can I contact support?",
        "type": "RELEVANT",
    },

    # Questions whose answers are NOT in our documents
    {
        "query": "What is the loyalty points policy?",
        "type": "UNKNOWN",
    },
    {
        "query": "What is the employee leave policy?",
        "type": "UNKNOWN",
    },
    {
        "query": "Do you provide international flights?",
        "type": "UNKNOWN",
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


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable "
            "is not set."
        )

    client = genai.Client(
        api_key=api_key
    )

    index = faiss.read_index(
        INDEX_FILE
    )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    print(
        f"Loaded {index.ntotal} indexed chunks."
    )

    print()
    print("===== Retrieval Score Experiment =====")
    print()

    for test in TEST_QUERIES:
        query = test["query"]
        query_type = test["type"]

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
            1,
        )

        distance = float(
            distances[0][0]
        )

        result_index = int(
            indices[0][0]
        )

        retrieved_text = chunks[
            result_index
        ]["text"]

        print(
            f"[{query_type}]"
        )
        print(
            f"Query: {query}"
        )
        print(
            f"Distance: {distance:.4f}"
        )
        print(
            f"Retrieved: {retrieved_text}"
        )
        print("-" * 60)


if __name__ == "__main__":
    main()
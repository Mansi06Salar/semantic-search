import json
import os

import faiss
import numpy as np

from google import genai


INDEX_FILE = "documents.index"
METADATA_FILE = "metadata.json"

# Educational threshold based on our current
# evaluation dataset.
DISTANCE_THRESHOLD = 0.75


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
    index = faiss.read_index(INDEX_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    return index, chunks


def retrieve(
    client,
    query,
    index,
    chunks,
    top_k=3,
):
    query_embedding = get_embedding(
        client,
        query,
    )

    query_embedding = np.array(
        [query_embedding],
        dtype="float32",
    )

    faiss.normalize_L2(query_embedding)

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


def is_relevant(retrieved_chunks):
    if not retrieved_chunks:
        return False

    best_distance = retrieved_chunks[0]["distance"]

    return best_distance < DISTANCE_THRESHOLD


def generate_answer(
    client,
    query,
    retrieved_chunks,
):
    context = "\n\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    prompt = f"""
Answer the user's question using only
the provided context.

If the answer cannot be found in the
context, say that the information is
not available in the provided documents.

Context:
{context}

Question:
{query}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "temperature": 0.2,
            "top_p": 0.5,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "answer": {
                        "type": "STRING"
                    },
                    "found": {
                        "type": "BOOLEAN"
                    },
                    "source": {
                        "type": "STRING"
                    }
                },
                "required": [
                    "answer",
                    "found",
                    "source"
                ]
            }
        },
    )

    return response.text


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

    index, chunks = load_index()

    print(
        f"Loaded {index.ntotal} indexed chunks."
    )

    query = input(
        "\nAsk a question: "
    )

    retrieved_chunks = retrieve(
        client,
        query,
        index,
        chunks,
        top_k=3,
    )

    print("\nRetrieved context:")

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):
        print(
            f"{i}. "
            f"Distance: {chunk['distance']:.4f}"
        )
        print(
            f"   {chunk['text']}"
        )

    if not is_relevant(
        retrieved_chunks
    ):
        print(
            "\nGenerated answer:"
        )
        print(
            "The information is not available "
            "in the provided documents."
        )
        return

    answer = generate_answer(
        client,
        query,
        retrieved_chunks,
    )

    result = json.loads(answer)

    print("\nGenerated answer:")
    print(result["answer"])

    print("Found:", result["found"])
    print("Source:", result["source"])


if __name__ == "__main__":
    main()
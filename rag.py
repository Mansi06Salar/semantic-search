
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

UNAVAILABLE_ANSWER = (
    "The information is not available "
    "in the provided documents."
)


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

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and metadata do not match: "
            f"{index.ntotal} vectors, "
            f"{len(chunks)} metadata chunks."
        )

    return index, chunks


def retrieve(
    client,
    query,
    index,
    chunks,
    top_k=3,
):
    if not query or not query.strip():
        return []

    if index.ntotal == 0:
        return []

    top_k = min(top_k, index.ntotal)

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
        # FAISS may return -1 when no valid
        # result is available.
        if index_id < 0:
            continue

        if index_id >= len(chunks):
            continue

        chunk = chunks[index_id]

        results.append(
            {
                "distance": float(distance),
                "text": chunk["text"],
                "chunk_id": chunk.get("chunk_id"),
                "document_id": chunk.get("document_id"),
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

Do not use outside knowledge.
Do not make up policies or details.

Context:
{context}

Question:
{query}

Return a JSON object with:
- answer: a concise answer to the question
- found: true if the context contains the answer,
  otherwise false
- source: the chunk IDs used to support the answer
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

    if not response.text:
        raise ValueError(
            "Gemini returned an empty answer."
        )

    result = json.loads(response.text)

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini answer must be a JSON object."
        )

    if not isinstance(result.get("answer"), str):
        raise ValueError(
            "Gemini answer is missing a valid answer field."
        )

    if not isinstance(result.get("found"), bool):
        raise ValueError(
            "Gemini answer is missing a valid found field."
        )

    if not isinstance(result.get("source"), str):
        raise ValueError(
            "Gemini answer is missing a valid source field."
        )

    return result


def answer_question(
    client,
    query,
    index,
    chunks,
    top_k=3,
):
    """
    Reusable RAG function.

    Returns a dictionary containing:
    answer, found, source, and retrieved_chunks.
    """

    retrieved_chunks = retrieve(
        client,
        query,
        index,
        chunks,
        top_k=top_k,
    )

    if not is_relevant(retrieved_chunks):
        return {
            "answer": UNAVAILABLE_ANSWER,
            "found": False,
            "source": "",
            "retrieved_chunks": retrieved_chunks,
        }

    result = generate_answer(
        client,
        query,
        retrieved_chunks,
    )

    result["retrieved_chunks"] = retrieved_chunks

    return result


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

    result = answer_question(
        client,
        query,
        index,
        chunks,
        top_k=3,
    )

    print("\nRetrieved context:")

    for i, chunk in enumerate(
        result["retrieved_chunks"],
        start=1,
    ):
        print(
            f"{i}. Distance: "
            f"{chunk['distance']:.4f}"
        )

        print(
            f"   {chunk['text']}"
        )

    print("\nGenerated answer:")
    print(result["answer"])

    print("Found:", result["found"])
    print("Source:", result["source"])


if __name__ == "__main__":
    main()

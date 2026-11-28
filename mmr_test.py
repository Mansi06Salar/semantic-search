import os
import json

import faiss
import numpy as np

from google import genai


INDEX_FILE = "documents.index"
METADATA_FILE = "metadata.json"


def get_embedding(client, text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )

    return np.array(
        response.embeddings[0].values,
        dtype="float32",
    )


def load_data():
    index = faiss.read_index(INDEX_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    return index, chunks


def cosine_similarity(vector_a, vector_b):
    return float(
        np.dot(vector_a, vector_b)
    )


def mmr_select(
    query_vector,
    candidate_vectors,
    candidate_indices,
    top_k=3,
    lambda_value=0.7,
):
    selected = []

    while len(selected) < top_k:
        best_score = -float("inf")
        best_position = None

        for position, candidate_index in enumerate(
            candidate_indices
        ):
            if candidate_index in selected:
                continue

            relevance = cosine_similarity(
                query_vector,
                candidate_vectors[position],
            )

            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(
                    cosine_similarity(
                        candidate_vectors[position],
                        candidate_vectors[
                            candidate_indices.index(
                                selected_index
                            )
                        ],
                    )
                    for selected_index in selected
                )

            mmr_score = (
                lambda_value * relevance
                - (1 - lambda_value) * redundancy
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_position = position

        selected.append(
            candidate_indices[best_position]
        )

    return selected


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

    index, chunks = load_data()

    query = input(
        "Enter a query: "
    )

    query_vector = get_embedding(
        client,
        query,
    )

    query_vector = query_vector.reshape(
        1, -1
    )

    faiss.normalize_L2(
        query_vector
    )

    # Retrieve more candidates than we
    # ultimately need.
    candidate_count = 6

    distances, indices = index.search(
        query_vector,
        candidate_count,
    )

    candidate_indices = [
        int(index_id)
        for index_id in indices[0]
    ]

    candidate_vectors = np.array(
        [
            index.reconstruct(index_id)
            for index_id in candidate_indices
        ],
        dtype="float32",
    )

    print("\nFAISS Top 6 candidates:")

    for rank, (distance, index_id) in enumerate(
        zip(
            distances[0],
            candidate_indices,
        ),
        start=1,
    ):
        print(
            f"{rank}. Distance: {distance:.4f}"
        )
        print(
            f"   {chunks[index_id]['text']}"
        )

    selected_indices = mmr_select(
        query_vector[0],
        candidate_vectors,
        candidate_indices,
        top_k=3,
        lambda_value=0.7,
    )

    print("\nMMR Selected Results:")

    for rank, index_id in enumerate(
        selected_indices,
        start=1,
    ):
        print(
            f"{rank}. {chunks[index_id]['text']}"
        )


if __name__ == "__main__":
    main()
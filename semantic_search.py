import argparse
import json
import os

import faiss
import numpy as np
from google import genai

from chunking import chunk_text


DOCUMENTS_FILE = "data/documents.txt"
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


def load_documents():
    with open(
        DOCUMENTS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        documents = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return documents


def create_chunks(documents):
    chunks = []

    for document_id, document in enumerate(documents):
        document_chunks = chunk_text(
            document,
            chunk_size=100,
            overlap_sentences=1,
        )

        for chunk in document_chunks:
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "document_id": document_id,
                    "text": chunk,
                }
            )

    return chunks


def create_faiss_index(client, chunks):
    embeddings = []

    for chunk in chunks:
        embedding = get_embedding(
            client,
            chunk["text"],
        )

        embeddings.append(embedding)

    embeddings = np.array(
        embeddings,
        dtype="float32",
    )

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embeddings)

    return index


def save_index(index, chunks):
    faiss.write_index(
        index,
        INDEX_FILE,
    )

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False,
        )


def load_index():
    index = faiss.read_index(
        INDEX_FILE
    )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    return index, chunks


def semantic_search(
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
                "chunk": chunks[index_id],
            }
        )

    return results


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Semantic search using "
            "Gemini embeddings and FAISS."
        )
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "Rebuild the FAISS index "
            "from the current documents."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment "
            "variable is not set."
        )

    client = genai.Client(
        api_key=api_key
    )

    documents = load_documents()

    print(
        f"Loaded {len(documents)} documents "
        f"from {DOCUMENTS_FILE}"
    )

    index_exists = (
        os.path.exists(INDEX_FILE)
        and os.path.exists(METADATA_FILE)
    )

    if args.rebuild or not index_exists:
        print("Creating chunks...")

        chunks = create_chunks(
            documents
        )

        print(
            f"Created {len(chunks)} chunks."
        )

        print("Creating FAISS index...")

        index = create_faiss_index(
            client,
            chunks,
        )

        save_index(
            index,
            chunks,
        )

        print(
            "FAISS index created and saved."
        )

    else:
        print(
            "Loading existing FAISS index..."
        )

        index, chunks = load_index()

    print(
        f"Indexed {index.ntotal} chunks."
    )

    query = "What is the return period?"

    results = semantic_search(
        client,
        query,
        index,
        chunks,
        top_k=3,
    )

    print()
    print(f"Query: {query}")
    print()
    print("Top search results:")

    for rank, result in enumerate(
        results,
        start=1,
    ):
        chunk = result["chunk"]

        print(
            f"{rank}. "
            f"Distance: "
            f"{result['distance']:.4f}"
        )

        print(
            f"   Document ID: "
            f"{chunk['document_id']}"
        )

        print(
            f"   Chunk ID: "
            f"{chunk['chunk_id']}"
        )

        print(
            f"   Text: "
            f"{chunk['text']}"
        )

        print()


if __name__ == "__main__":
    main()
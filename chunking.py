import re


def split_into_sentences(text):
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip(),
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def chunk_text(
    text,
    chunk_size=100,
    overlap_sentences=1,
):
    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if overlap_sentences < 0:
        raise ValueError(
            "overlap_sentences cannot be negative."
        )

    sentences = split_into_sentences(text)

    chunks = []
    current_sentences = []

    for sentence in sentences:
        candidate = current_sentences + [sentence]

        candidate_text = " ".join(candidate)

        if (
            current_sentences
            and len(candidate_text) > chunk_size
        ):
            chunks.append(
                " ".join(current_sentences)
            )

            overlap_start = max(
                0,
                len(current_sentences)
                - overlap_sentences,
            )

            current_sentences = (
                current_sentences[overlap_start:]
            )

            current_sentences.append(sentence)

        else:
            current_sentences.append(sentence)

    if current_sentences:
        chunks.append(
            " ".join(current_sentences)
        )

    return chunks


def main():
    text = (
        "Customers can return eligible products within 30 days "
        "of delivery. Products must be unused and in their "
        "original packaging. To request a return, customers "
        "should contact support and provide their order number."
    )

    chunks = chunk_text(
        text,
        chunk_size=100,
        overlap_sentences=1,
    )

    print(f"Original text length: {len(text)}")
    print(f"Number of chunks: {len(chunks)}")

    print()

    for i, chunk in enumerate(chunks, start=1):
        print(f"Chunk {i}:")
        print(chunk)
        print(f"Chunk length: {len(chunk)}")
        print("-" * 60)


if __name__ == "__main__":
    main()
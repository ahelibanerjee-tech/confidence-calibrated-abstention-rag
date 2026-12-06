from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split page texts into overlapping word-based chunks.

    Chunk IDs are stable strings ("<file>::p<page>::c<n>") so that
    re-indexing the same PDFs always produces the same IDs.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    all_chunks = []

    for page in pages:

        words = page["text"].split()

        start = 0
        chunk_index = 0

        while start < len(words):

            end = start + chunk_size

            chunk_content = " ".join(words[start:end])

            if chunk_content.strip():

                all_chunks.append({
                    "chunk_id": f"{page['source']}::p{page['page']}::c{chunk_index}",
                    "source": page["source"],
                    "page": page["page"],
                    "text": chunk_content
                })

                chunk_index += 1

            if end >= len(words):
                break

            start = end - overlap

    return all_chunks

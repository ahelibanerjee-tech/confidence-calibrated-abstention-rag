"""Build (or rebuild) the vector index from the PDFs in the data folder."""

from config import DATA_DIR
from chunking import chunk_text
from embeddings import EmbeddingModel
from ingestion import load_all_pdfs
from vector_store import VectorStore


def build_index(
    data_dir=DATA_DIR,
    reset=True,
    embedding_model=None,
    vector_store=None
):
    """
    PDFs -> pages -> chunks -> embeddings -> ChromaDB.

    Returns the number of chunks stored (0 if no text was found).
    Existing models/stores can be passed in to avoid reloading them.
    """

    pages = load_all_pdfs(data_dir)

    if not pages:
        return 0

    chunks = chunk_text(pages)

    if not chunks:
        return 0

    embedding_model = embedding_model or EmbeddingModel()
    vector_store = vector_store or VectorStore()

    embeddings = embedding_model.generate_embeddings(
        [chunk["text"] for chunk in chunks]
    )

    if reset:
        vector_store.reset()

    vector_store.add_chunks(chunks, embeddings)

    return len(chunks)


if __name__ == "__main__":

    total = build_index()

    print("\n==============================")
    print("CHUNKS INDEXED:", total)
    print("==============================")

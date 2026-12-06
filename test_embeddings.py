from ingestion import load_all_pdfs
from chunking import chunk_text
from embeddings import EmbeddingModel


def main():

    pages = load_all_pdfs()

    chunks = chunk_text(pages)

    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        print("No text found. Add PDFs to the data folder first.")
        return

    embedding_model = EmbeddingModel()

    vectors = embedding_model.generate_embeddings(texts)

    print("\n==============================")
    print("TOTAL CHUNKS:", len(texts))
    print("VECTOR SHAPE:", vectors.shape)
    print("FIRST VECTOR:", vectors[0][:10])
    print("==============================")


if __name__ == "__main__":
    main()

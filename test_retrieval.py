from embeddings import EmbeddingModel
from vector_store import VectorStore
from retrieval import Retriever


def main():

    retriever = Retriever(
        vector_store=VectorStore(),
        embedding_model=EmbeddingModel()
    )

    query = "What is an artificial neural network?"

    results = retriever.retrieve_documents(query, top_k=3)

    print("\n===================================")
    print("USER QUESTION:", query)
    print("===================================")

    if not results:
        print("No results. Build the index first (python indexing.py).")
        return

    for i, result in enumerate(results, start=1):

        print(f"\nRESULT {i}")
        print("-----------------------------------")
        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Distance:", result["distance"])
        print("Similarity:", result["similarity"])
        print("\nRetrieved Text:")
        print(result["text"])


if __name__ == "__main__":
    main()

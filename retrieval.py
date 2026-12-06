from confidence import distance_to_similarity


class Retriever:

    def __init__(self, vector_store, embedding_model):

        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve_documents(self, query, top_k=3):
        """
        Return the top_k most similar chunks, best first.

        Each result has: chunk_id, text, source, page, distance, similarity.
        """

        count = self.vector_store.get_collection_count()

        if count == 0 or not query or not query.strip():
            return []

        top_k = max(1, min(top_k, count))

        query_embedding = self.embedding_model.generate_query_embedding(query)

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]

        retrieved_chunks = []

        for i in range(len(documents)):

            retrieved_chunks.append({
                "chunk_id": ids[i],
                "text": documents[i],
                "source": metadatas[i]["source"],
                "page": metadatas[i]["page"],
                "distance": distances[i],
                "similarity": distance_to_similarity(distances[i])
            })

        return retrieved_chunks

    # Alias kept for older scripts
    search = retrieve_documents

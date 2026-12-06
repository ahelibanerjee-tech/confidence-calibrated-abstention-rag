import chromadb

from config import DB_PATH, COLLECTION_NAME

# Chroma limits how many records can be written in one call
BATCH_SIZE = 500


class VectorStore:

    def __init__(self, db_path=DB_PATH, collection_name=COLLECTION_NAME):

        self.client = chromadb.PersistentClient(path=str(db_path))

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print("ChromaDB initialized successfully!")

    def add_chunks(self, chunks, embeddings):
        """Insert or update chunks (safe to run repeatedly)."""

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        for start in range(0, len(chunks), BATCH_SIZE):

            batch = chunks[start:start + BATCH_SIZE]
            batch_embeddings = embeddings[start:start + BATCH_SIZE]

            self.collection.upsert(
                ids=[str(c["chunk_id"]) for c in batch],
                embeddings=batch_embeddings.tolist(),
                documents=[c["text"] for c in batch],
                metadatas=[
                    {"source": c["source"], "page": c["page"]}
                    for c in batch
                ]
            )

        print(f"{len(chunks)} chunks stored successfully!")

    def reset(self):
        """Remove every chunk (keeps the collection handle valid)."""

        existing_ids = self.collection.get(include=[])["ids"]

        for start in range(0, len(existing_ids), BATCH_SIZE):
            self.collection.delete(ids=existing_ids[start:start + BATCH_SIZE])

    def get_collection_count(self):

        return self.collection.count()

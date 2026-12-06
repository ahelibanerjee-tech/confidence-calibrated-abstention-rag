from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME


class EmbeddingModel:

    def __init__(self, model_name=EMBEDDING_MODEL_NAME):

        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts, show_progress_bar=True):

        return self.model.encode(
            texts,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True
        )

    def generate_query_embedding(self, query):

        return self.model.encode(
            query,
            convert_to_numpy=True
        )

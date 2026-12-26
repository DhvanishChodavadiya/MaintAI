from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generate numerical embeddings for documents and user queries.
    """

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Load the sentence transformer model.
        """

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

    def embed_texts(self, texts):
        """
        Generate embeddings for multiple text passages.

        Returns a 2D NumPy array.
        """

        if not texts:
            raise ValueError("Text list cannot be empty.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All inputs must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings

    def embed_query(self, query):
        """
        Generate an embedding for a single user query.

        Returns a 1D NumPy array.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return query_embedding

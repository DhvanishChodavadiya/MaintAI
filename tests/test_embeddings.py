from backend.rag.embeddings import EmbeddingGenerator


def main():

    print("Initializing embedding model...")

    embedding_generator = EmbeddingGenerator()

    print("Model loaded successfully!")
    print("Embedding dimension:", embedding_generator.embedding_dimension)

    # Test document embeddings
    documents = [
        "Inspect the machine lubrication system.",
        "Check the coolant level regularly.",
        "Examine the electrical connections."
    ]

    document_embeddings = embedding_generator.embed_texts(documents)

    print("\nDocument Embedding Results")
    print("--------------------------")
    print("Number of documents:", len(documents))
    print("Embedding shape:", document_embeddings.shape)

    # Test query embedding
    query = "How should I inspect machine lubrication?"

    query_embedding = embedding_generator.embed_query(query)

    print("\nQuery Embedding Results")
    print("-----------------------")
    print("Query:", query)
    print("Embedding shape:", query_embedding.shape)

    print("\nEmbedding test completed successfully.")


if __name__ == "__main__":
    main()

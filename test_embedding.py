
from rag import embeddings

try:
    result = embeddings.embed_query(
        "What is accelerated generative AI?"
    )

    print("Embedding successful!")
    print("Vector dimensions:", len(result))
    print("First five values:", result[:5])

except Exception as e:
    print("Embedding failed!")
    print(type(e).__name__, str(e))

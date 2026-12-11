
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


# STEP 1: Load the embedding model
MODEL_NAME = "intfloat/e5-base-v2"

model = SentenceTransformer(MODEL_NAME)


# STEP 2: Generate embeddings for PDF chunks
def create_embeddings(chunks):

    texts = [
        "passage: " + chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings.astype("float32")


# STEP 3: Create FAISS index
def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# STEP 4: Build complete document index
def build_index(chunks):

    if not chunks:
        raise ValueError("No text found in the PDF.")

    embeddings = create_embeddings(chunks)

    index = create_faiss_index(embeddings)

    return index, chunks


# STEP 5: Search for relevant chunks
def search_chunks(question, index, chunks, top_k=3):

    query_embedding = model.encode(
        ["query: " + question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "score": float(score),
            "chunk_id": chunks[idx]["chunk_id"]
        })

    return results

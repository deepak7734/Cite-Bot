from sentence_transformers import SentenceTransformer, util
import os
import pickle
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

EMBEDDING_DIR = "stored_embeddings"

def retrieve_relevant_chunks(query, filename, top_k=3):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(filename)[0]}_embeddings.pkl")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Embeddings for {filename} not found. Generate them first.")

    # Load chunks and embeddings
    with open(emb_path, "rb") as f:
        chunks, doc_embeddings = pickle.load(f)

    if len(chunks) == 0:
        return []

    # Embed the query
    query_embedding = model.encode([query])

    # Compute similarity
    scores = util.cos_sim(query_embedding, doc_embeddings)[0]

    # Ensure top_k does not exceed number of chunks
    top_k = min(top_k, len(chunks))

    # Get top k chunks safely
    top_indices = np.argsort(scores.cpu().numpy())[-top_k:][::-1]  # convert to numpy if tensor

    return [chunks[i] for i in top_indices]

    emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(filename)[0]}_embeddings.pkl")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Embeddings for {filename}")

    with open(emb_path, "rb") as f:
        chunks, doc_embeddings = pickle.load(f)
    
    query_embedding = model.encode([query])

    scores = util.cos_sim(query_embedding, doc_embeddings)[0]

    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]
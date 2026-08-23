from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pickle

EMBEDDING_DIR = "stored_embeddings"
os.makedirs(EMBEDDING_DIR, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(chunk, filename):
    embeddings = model.encode(chunk, show_progress_bar=True)
    emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(filename)[0]}_embeddings.pkl")

    with open(emb_path, "wb") as f:
        pickle.dump((chunk, embeddings), f)
    
    return emb_path


def load_embeddings(filename):
    emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(filename)[0]}_embeddings.pkl")
    if os.path.exists(emb_path):
        with open(emb_path, "rb") as f:
            return pickle.load(f)
    return None
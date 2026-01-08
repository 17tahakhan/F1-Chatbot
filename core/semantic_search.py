import os
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

EMBEDDING_DIR = "embeddings"

# SentenceTransformer assets
EMBEDDINGS_PATH = os.path.join(EMBEDDING_DIR, "f1_facts_embeddings.pkl")
FACTS_PATH = os.path.join(EMBEDDING_DIR, "facts.pkl")
MODEL_PATH = os.path.join(EMBEDDING_DIR, "sbert_model.pkl")

# TF‑IDF fallback assets (from the previous version of the project)
TFIDF_EMBEDDINGS_PATH = os.path.join(EMBEDDING_DIR, "tfidf_embeddings.pkl")
TFIDF_VECTORIZER_PATH = os.path.join(EMBEDDING_DIR, "tfidf_vectorizer.pkl")


def _ensure_non_empty(path: str, label: str) -> None:
    """Raise if the given file is missing or empty."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"{label} is missing or empty at {path}")


def load_sbert_resources():
    """Load SBERT model, embeddings, and facts; raise informative errors on failure."""
    _ensure_non_empty(EMBEDDINGS_PATH, "SBERT embeddings")
    _ensure_non_empty(FACTS_PATH, "Facts file")

    try:
        with open(EMBEDDINGS_PATH, "rb") as f:
            embeddings = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load SBERT embeddings ({exc})")

    with open(FACTS_PATH, "rb") as f:
        facts = pickle.load(f)

    # Try to load saved model, otherwise load fresh (may require torch)
    try:
        if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
        else:
            model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "SBERT model could not be loaded. "
            "If you lack torch/CUDA support, try the TF‑IDF fallback."
        ) from exc

    return model, embeddings, facts


def load_tfidf_resources():
    """Load TF‑IDF vectorizer, embeddings, and facts for a lightweight fallback."""
    _ensure_non_empty(TFIDF_VECTORIZER_PATH, "TF-IDF vectorizer")
    _ensure_non_empty(TFIDF_EMBEDDINGS_PATH, "TF-IDF embeddings")
    _ensure_non_empty(FACTS_PATH, "Facts file")

    with open(TFIDF_VECTORIZER_PATH, "rb") as f:
        vectorizer: TfidfVectorizer = pickle.load(f)

    with open(TFIDF_EMBEDDINGS_PATH, "rb") as f:
        embeddings = pickle.load(f)

    with open(FACTS_PATH, "rb") as f:
        facts = pickle.load(f)

    return vectorizer, embeddings, facts


def semantic_search(query, top_k=5, threshold=0.45):
    """
    Perform semantic search using SBERT embeddings and cosine similarity.
    Falls back to TF‑IDF embeddings if SBERT assets cannot be loaded
    (e.g., torch DLL issues on Windows).
    """
    errors = []

    # Primary: SBERT
    try:
        model, embeddings, facts = load_sbert_resources()
        query_embedding = model.encode(query, normalize_embeddings=True)
        similarities = cosine_similarity([query_embedding], embeddings)[0]
        ranked_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in ranked_indices[:top_k]:
            score = similarities[idx]
            if score >= threshold:
                results.append((facts[idx], float(score)))

        return results
    except Exception as exc:  # noqa: BLE001
        errors.append(f"SBERT search failed: {exc}")

    # Fallback: TF‑IDF (lighter, no torch dependency)
    try:
        vectorizer, embeddings, facts = load_tfidf_resources()
        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, embeddings)[0]
        ranked_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in ranked_indices[:top_k]:
            score = similarities[idx]
            if score >= threshold:
                results.append((facts[idx], float(score)))

        return results
    except Exception as exc:  # noqa: BLE001
        errors.append(f"TF-IDF search failed: {exc}")
        raise RuntimeError(
            "Unable to load any embeddings. "
            + " | ".join(errors)
        ) from exc

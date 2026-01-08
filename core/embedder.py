"""
Embedder Module
Main entry point for generating sentence embeddings from F1 facts.
Uses sentence-transformers (not TF-IDF or keyword-based methods).
"""
from core.fact_builder import build_embeddings

if __name__ == "__main__":
    build_embeddings()



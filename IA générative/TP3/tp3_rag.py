import os
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Robustly load environment variables from root
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

# --- Étape 2 & 4 : BoW and Similarity ---
def test_bow_and_similarity():
    print("--- Étape 2 & 4 : BoW and Similarity ---")
    corpus = [
        "Demonstration text, first document",
        "Demo text, and here's a second document.",
    ]
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(corpus).toarray()

    def cosine_similarity(A, B):
        return np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B))

    sim = cosine_similarity(X[0], X[1])
    print(f"BoW Similarity (0 vs 1): {sim:.4f}")

# --- Étape 3 : Transformers Embeddings ---
def test_transformers():
    print("\n--- Étape 3 : Transformers Embeddings ---")
    sentences = ["This is an example sentence.", "Each sentence is converted into a vector."]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    embeddings = model.encode(sentences)
    print(f"Transformers Embedding size: {len(embeddings[0])}")

# --- Étape 6 : RAG Basique ---
def basic_rag():
    print("\n--- Étape 6 : RAG Basique ---")
    llm = ChatMistralAI(
        model="mistral-large-2411",
        api_key=os.getenv("MISTRAL_API_KEY")
    )
    query = "What is Mycobacterium kansasii ?"
    context = "Mycobacterium kansasii is a species of acid-fast bacteria belonging to the genus Mycobacterium."

    prompt = f"Question: {query}\n\nContext: {context}\n\nRéponds en français."

    try:
        response = llm.invoke(prompt)
        print(f"Réponse RAG : {response.content}")
    except Exception as e:
        print(f"RAG Basique failed (API Key?): {e}")

if __name__ == "__main__":
    test_bow_and_similarity()
    test_transformers()
    basic_rag()

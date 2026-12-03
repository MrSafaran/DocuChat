import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# OpenAI-compatible LLM Providers
LLM_PROVIDERS = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "auto",
        "env_key": GROQ_API_KEY,
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "env_key": GEMINI_API_KEY,
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "env_key": OPENROUTER_API_KEY,
    },
    "Ollama (Local)": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
        "env_key": "ollama",
    },
}

# Retrieval & Reranking models
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Chunking & Hybrid Retrieval hyperparameters
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 250
INITIAL_TOP_K = 20
FINAL_TOP_K = 5
RRF_K = 60
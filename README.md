# 📄 DocuChat — Hybrid RAG PDF Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-00599C)
![OpenAI Compatible](https://img.shields.io/badge/LLM-OpenAI%20Compatible-412991)

**DocuChat** is a lightweight, modular PDF Q&A assistant powered by **Hybrid Retrieval-Augmented Generation (RAG)**. Upload any PDF document and get fast, accurate, page-cited answers with token-by-token streaming—using your choice of cloud or local LLMs.

---

## ✨ Key Features

- **🔍 Hybrid Search (Semantic + Keyword):** Combines `FAISS` (`BAAI/bge-small-en-v1.5`) with `BM25` via Reciprocal Rank Fusion (RRF) so neither conceptual meaning nor exact keywords are missed.
- **🎯 Cross-Encoder Reranking:** Re-scores candidate passages with `ms-marco-MiniLM-L-6-v2` before sending them to the LLM, drastically reducing noise and hallucinations.
- **💬 Conversational Memory:** Automatically rewrites follow-up questions into standalone search queries so pronouns and context carry over naturally.
- **🔌 Multi-Provider LLM Support:** Works out of the box with **Groq**, **Google Gemini**, **OpenRouter**, and local **Ollama** via the standard OpenAI SDK.
- **⚡ Modern Streaming UI:** Clean dark-mode Streamlit interface featuring live token streaming, retrieval latency tracking, and expandable source inspection with exact page citations.

---

## 🏗️ How It Works

```text
  User Question + Chat History
               │
               ▼
     [ Query Rewriter (LLM) ] ──► Standalone Search Query
                                            │
                       ┌────────────────────┴────────────────────┐
                       ▼                                         ▼
         [ Dense Search: FAISS ]                   [ Sparse Search: BM25 ]
                       └────────────────────┬────────────────────┘
                                            ▼
                           [ Reciprocal Rank Fusion (RRF) ]
                                            │
                                            ▼
                             [ Cross-Encoder Reranker ]
                                            │
                                            ▼
                         [ Top-K Passages + Page Metadata ]
                                            │
                                            ▼
                      [ LLM Streaming Generation + Citations ]
```

---

## 🔌 Supported LLM Providers

Switch providers anytime from the sidebar—no code changes required:

| Provider | Default Model | API Key / Setup |
| :--- | :--- | :--- |
| **Groq** | `auto` (auto-detects active model) | `GROQ_API_KEY` |
| **Google Gemini** | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| **OpenRouter** | `meta-llama/llama-3.3-70b-instruct:free` | `OPENROUTER_API_KEY` |
| **Ollama (Local)** | `llama3.2` | Runs locally on `localhost:11434` (no key needed) |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Set up a virtual environment & install dependencies
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure API keys (Optional)
Create a `.env` file in the root directory (or enter your key directly in the app sidebar):
```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
```

### 4. Launch the app
```bash
streamlit run app.py
```

---

## ⚙️ Customization & Testing

- **Hyperparameters & Models:** Edit `config.py` to adjust `CHUNK_SIZE`, `CHUNK_OVERLAP`, `FINAL_TOP_K`, or swap embedding/reranker models.
- **Automated Testing:** An `LLM-as-a-Judge` script (`evaluate_rag.py`) is included to test retrieval recall, faithfulness, and answer accuracy on your own PDFs:
  ```bash
  python evaluate_rag.py
  ```

---

## 📁 Project Structure

```text
.
├── .streamlit/
│   └── config.toml       # Custom dark UI theme
├── app.py                # Streamlit web interface
├── config.py             # Models, providers, and RAG parameters
├── rag_engine.py         # PDF ingestion, FAISS, BM25, RRF, and Reranker
├── llm_client.py         # Multi-provider OpenAI-compatible LLM client
├── evaluate_rag.py       # Automated RAG quality testing utility
├── requirements.txt      # Python dependencies
├── .env                  # Local API keys (git-ignored)
└── .gitignore
```
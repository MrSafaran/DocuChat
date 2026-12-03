import time
import streamlit as st
from rag_engine import RAGEngine
from llm_client import LLMClient
import config

# Page configuration
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .stChatMessage { border-radius: 12px; padding: 0.75rem 1rem; }
        div[data-testid="stMetricValue"] { font-size: 1.3rem; }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def get_engine() -> RAGEngine:
    return RAGEngine()


engine = get_engine()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "doc_info" not in st.session_state:
    st.session_state["doc_info"] = None

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ Workspace")
    st.caption("Hybrid Search (FAISS + BM25 + RRF) & Cross-Encoder Reranking")

    # Provider & Model selection
    provider = st.selectbox("LLM Provider", list(config.LLM_PROVIDERS.keys()))
    provider_cfg = config.LLM_PROVIDERS[provider]

    model_input = st.text_input(
        "Model Name",
        value=provider_cfg["default_model"],
        help="Use 'auto' for Groq to automatically pick an active model."
    )

    api_key_input = st.text_input(
        f"{provider} API Key",
        value=provider_cfg["env_key"] or "",
        type="password",
        help="Loaded automatically from .env if configured. For Ollama, any text works."
    )

    st.divider()
    uploaded_pdf = st.file_uploader("Upload PDF Document", type=["pdf"])

    if uploaded_pdf and st.button("🚀 Process & Index", use_container_width=True, type="primary"):
        with st.spinner("Extracting text, chunking, and building Hybrid Index..."):
            start_t = time.perf_counter()
            num_chunks = engine.index_pdf(uploaded_pdf)
            elapsed = time.perf_counter() - start_t

            st.session_state["doc_info"] = {
                "name": uploaded_pdf.name,
                "chunks": num_chunks,
                "index_time": elapsed
            }
            st.session_state["messages"] = []
            st.success("Indexed successfully!")

    # Active document stats
    if st.session_state["doc_info"]:
        info = st.session_state["doc_info"]
        st.divider()
        st.subheader("📊 Active Document")
        st.markdown(f"**File:** `{info['name']}`")
        col1, col2 = st.columns(2)
        col1.metric("Chunks", info["chunks"])
        col2.metric("Index Time", f"{info['index_time']:.1f}s")

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

# --- Main Chat Area ---
st.title("📄 Document Analysis Assistant")
st.caption(f"Provider: `{provider}`  |  Embedding: `{config.EMBEDDING_MODEL_NAME}`  |  Reranker: `{config.RERANKER_MODEL_NAME}`")

# Render existing chat history with preserved sources
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"🔍 Sources & Search Details ({msg['latency']:.2f}s)"):
                if msg.get("rewritten_query"):
                    st.info(f"**Rewritten Query:** {msg['rewritten_query']}")
                for rank, (score, item) in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Rank {rank} | Page {item['page']} | Reranker Score: `{score:.2f}`**")
                    st.caption(item["text"])
                    st.divider()

# Handle user input
if prompt := st.chat_input("Ask a question about the uploaded PDF..."):
    if not api_key_input:
        st.error(f"Please provide a valid {provider} API Key in the sidebar or `.env` file.")
    elif not st.session_state["doc_info"]:
        st.warning("Please upload and index a PDF document first.")
    else:
        prior_history = st.session_state["messages"].copy()
        st.session_state["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                llm = LLMClient(provider=provider, api_key=api_key_input, model=model_input)

                with st.status("Searching document...", expanded=False) as status:
                    t0 = time.perf_counter()
                    standalone_query = llm.rewrite_query(prompt, prior_history)
                    results = engine.retrieve(standalone_query)
                    retrieval_time = time.perf_counter() - t0
                    status.update(
                        label=f"Retrieved {len(results)} passages in {retrieval_time:.2f}s",
                        state="complete"
                    )

                answer = st.write_stream(llm.stream_grounded_answer(standalone_query, results))

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results,
                    "latency": retrieval_time,
                    "rewritten_query": standalone_query if standalone_query.lower() != prompt.lower() else None
                })
                st.rerun()

            except Exception as e:
                st.error(f"Error communicating with {provider}: {e}")
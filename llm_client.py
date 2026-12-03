import json
from openai import OpenAI
import config


class LLMClient:
    """Universal OpenAI-compatible LLM client supporting Groq, Gemini, OpenRouter, and Ollama."""

    def __init__(
        self,
        provider: str = "Groq",
        api_key: str = None,
        model: str = None,
        base_url: str = None,
    ):
        provider_cfg = config.LLM_PROVIDERS.get(provider, config.LLM_PROVIDERS["Groq"])
        key = api_key or provider_cfg["env_key"]
        url = base_url or provider_cfg["base_url"]

        if not key:
            raise ValueError(f"API Key for {provider} is missing. Set it in .env or the sidebar.")

        self.provider = provider
        self.client = OpenAI(api_key=key, base_url=url)
        requested_model = model or provider_cfg["default_model"]
        self.active_model = self._resolve_model(requested_model)

    def _resolve_model(self, requested_model: str) -> str:
        """Auto-select an active text model if set to 'auto' (useful for Groq)."""
        if requested_model and requested_model.lower() != "auto":
            return requested_model

        available = [
            m.id for m in self.client.models.list().data
            if all(x not in m.id.lower() for x in ["whisper", "guard", "tts", "orpheus"])
        ]
        return next((m for m in available if "qwen" in m.lower() or "llama" in m.lower()), available[0])

    def rewrite_query(self, query: str, chat_history: list) -> str:
        """Rewrite a follow-up question into a standalone search query using recent conversation history."""
        if not chat_history:
            return query

        recent_history = chat_history[-4:]
        history_str = "\n".join(
            [f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history]
        )

        system_prompt = (
            "You are a query reformulation assistant for a RAG search engine. "
            "Given the recent conversation history and the user's latest question, "
            "rewrite the latest question into a clear, standalone search query that resolves all pronouns "
            "and implicit references. If the question is already standalone, return it unchanged. "
            "Output ONLY the rewritten query with no explanations or quotes."
        )

        response = self.client.chat.completions.create(
            model=self.active_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Chat History:\n{history_str}\n\nLatest Question: {query}"}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content.strip()

    def _build_rag_messages(self, query: str, retrieved_chunks: list) -> list:
        context_blocks = [
            f"[Page {item['page']} | Score: {score:.2f}]:\n{item['text']}"
            for score, item in retrieved_chunks
        ]
        context_str = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are a highly accurate document analysis assistant. "
            "Answer the user's question comprehensively and strictly using ONLY the provided context. "
            "Always cite the page number(s) like (Page X) when stating facts. "
            "If the context does not contain the answer, explicitly state that the document does not cover this."
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}"}
        ]

    def generate_grounded_answer(self, query: str, retrieved_chunks: list) -> str:
        """Generate a complete grounded answer (used by evaluation scripts)."""
        response = self.client.chat.completions.create(
            model=self.active_model,
            messages=self._build_rag_messages(query, retrieved_chunks),
            temperature=0.1
        )
        return response.choices[0].message.content

    def stream_grounded_answer(self, query: str, retrieved_chunks: list):
        """Stream a grounded answer token-by-token."""
        stream = self.client.chat.completions.create(
            model=self.active_model,
            messages=self._build_rag_messages(query, retrieved_chunks),
            temperature=0.1,
            stream=True
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def evaluate_json(self, prompt: str) -> dict:
        """Run an objective evaluation prompt and return a structured JSON score and reason."""
        response = self.client.chat.completions.create(
            model=self.active_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an objective scientific evaluator for RAG systems. "
                        "Always respond ONLY with a valid JSON object containing 'score' (a float between 0.0 and 1.0) "
                        "and 'reason' (a brief 1-sentence explanation). Do not output markdown or extra text."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
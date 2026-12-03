import numpy as np
from rag_engine import RAGEngine
from llm_client import LLMClient


def evaluate_sample(engine: RAGEngine, llm: LLMClient, sample: dict) -> dict:
    """Evaluate a single Q&A test case on Page Recall, Faithfulness, and Answer Correctness."""
    question = sample["question"]
    gt_answer = sample["ground_truth_answer"]
    gt_page = sample.get("ground_truth_page")

    top_results = engine.retrieve(question)
    generated_answer = llm.generate_grounded_answer(question, top_results)

    retrieved_pages = [item["page"] for _, item in top_results]
    retrieved_context = "\n---\n".join(
        [f"[Page {item['page']}]: {item['text']}" for _, item in top_results]
    )

    # Metric 1: Page Recall@K
    page_recall = 1.0 if (gt_page is not None and gt_page in retrieved_pages) else 0.0

    # Metric 2: Faithfulness
    faithfulness_prompt = (
        f"Context:\n{retrieved_context}\n\n"
        f"Generated Answer:\n{generated_answer}\n\n"
        "Task: Evaluate Faithfulness. Score 1.0 if ALL claims in the Generated Answer are strictly supported "
        "by the Context without any external assumptions or hallucinations. Score 0.0 if it invents facts."
    )
    faith_res = llm.evaluate_json(faithfulness_prompt)

    # Metric 3: Answer Correctness
    correctness_prompt = (
        f"Question: {question}\n"
        f"Ground Truth Answer: {gt_answer}\n"
        f"Generated Answer: {generated_answer}\n\n"
        "Task: Evaluate Answer Correctness. Compare the Generated Answer against the Ground Truth Answer. "
        "Score 1.0 if it captures all key facts accurately, 0.5 if partially correct, 0.0 if wrong or missing key facts."
    )
    corr_res = llm.evaluate_json(correctness_prompt)

    return {
        "question": question,
        "retrieved_pages": retrieved_pages,
        "page_recall": page_recall,
        "faithfulness": faith_res["score"],
        "faithfulness_reason": faith_res["reason"],
        "correctness": corr_res["score"],
        "correctness_reason": corr_res["reason"]
    }


if __name__ == "__main__":
    PDF_PATH = "sample.pdf"

    print("Initializing RAG Engine and LLM Client...")
    engine = RAGEngine()
    llm = LLMClient()

    print(f"Indexing {PDF_PATH}...")
    num_chunks = engine.index_pdf(PDF_PATH)
    print(f"Indexed {num_chunks} chunks. Judge model: {llm.active_model}\n" + "=" * 70)

    # Replace or extend with your 10 CFRAG evaluation test cases
    eval_dataset = [
        {
            "question": "What is CFRAG and what two main challenges does it address?",
            "ground_truth_answer": "CFRAG adapts Collaborative Filtering to Retrieval-Augmented Generation (RAG) for personalized text generation. It addresses two challenges: (1) how to incorporate collaborative information without explicit user similarity labels, and (2) how to retrieve documents that support personalized LLM generation.",
            "ground_truth_page": 1
        },
        {
            "question": "Which benchmark is used to validate the effectiveness of CFRAG?",
            "ground_truth_answer": "CFRAG is validated on the Language Model Personalization (LaMP) benchmark.",
            "ground_truth_page": 1
        },
        {
            "question": "What does the example in Figure 1 illustrate about collaborative information?",
            "ground_truth_answer": "Figure 1 illustrates that using only the current user's history, existing RAG can infer that 'She' refers to Hillary Clinton, but by retrieving from similar users' histories, CFRAG can further infer that 'his' refers to Donald Trump, leading to a better personalized generation result.",
            "ground_truth_page": 2
        },
        {
            "question": "What are the three main stages of the CFRAG architecture?",
            "ground_truth_answer": "The three main stages are: (1) User Retrieval, (2) Document Retrieval, and (3) Document Rerank.",
            "ground_truth_page": 3
        },
        {
            "question": "In the problem formulation, what are U_retrieved, D_retrieved, and D_reranked?",
            "ground_truth_answer": "U_retrieved is the top-m most similar users retrieved for user u. D_retrieved is the set of m × k documents retrieved from the histories of these m users. D_reranked is the final top-k documents obtained after reranking.",
            "ground_truth_page": 3
        },
        {
            "question": "How is the user embedding obtained in CFRAG?",
            "ground_truth_answer": "Each document in the user's history is encoded with an embedding model, positional embeddings are added, a transformer encoder encodes the history, and mean pooling is applied to the transformer output to obtain the user embedding.",
            "ground_truth_page": 4
        },
        {
            "question": "What data augmentation methods are used to generate different views of a user's history?",
            "ground_truth_answer": "The three data augmentation methods are Document Crop, Document Mask, and Document Reorder.",
            "ground_truth_page": 4
        },
        {
            "question": "What loss function is used to train user embeddings for retrieving similar users?",
            "ground_truth_answer": "User embeddings are trained using contrastive learning with the InfoNCE loss.",
            "ground_truth_page": 4
        },
        {
            "question": "How is the total retrieval score S_u,q,d^retriever computed?",
            "ground_truth_answer": "It is computed as a weighted combination: S_u,q,d^retriever = (1 - α) S_q,d^retriever + α S_u,d^retriever, where S_q,d^retriever is semantic relevance and S_u,d^retriever is the user preference score.",
            "ground_truth_page": 5
        },
        {
            "question": "How are the personalized retriever and reranker trained using LLM feedback?",
            "ground_truth_answer": "Candidate documents are concatenated with the query and fed to the LLM, and the LLM outputs are evaluated against the target output. The retriever is trained by minimizing the KL divergence between the retriever's score distribution and the LLM-evaluated document distribution; the reranker is trained using a similar LLM-feedback-based approach.",
            "ground_truth_page": 5
        }
    ]

    results = []
    for i, item in enumerate(eval_dataset, start=1):
        res = evaluate_sample(engine, llm, item)
        results.append(res)
        print(f"Test #{i}: {res['question']}")
        print(f"  - Retrieved Pages : {res['retrieved_pages']} (Expected: {item['ground_truth_page']}) -> Recall: {res['page_recall']*100:.0f}%")
        print(f"  - Faithfulness    : {res['faithfulness']*100:.1f}% | Note: {res['faithfulness_reason']}")
        print(f"  - Correctness     : {res['correctness']*100:.1f}% | Note: {res['correctness_reason']}")
        print("-" * 70)

    print("\nFINAL RAG BENCHMARK REPORT:")
    print(f"  * Mean Page Recall@{len(results[0]['retrieved_pages']) if results else 4} : {np.mean([r['page_recall'] for r in results]) * 100:.2f}%")
    print(f"  * Mean Faithfulness     : {np.mean([r['faithfulness'] for r in results]) * 100:.2f}%")
    print(f"  * Mean Answer Accuracy  : {np.mean([r['correctness'] for r in results]) * 100:.2f}%")
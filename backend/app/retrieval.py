import os
from langchain_mistralai import ChatMistralAI
from app.ingestion import embedding_model, qdrant_client, COLLECTION_NAME

# Single shared LLM client, instantiated once at module load to avoid
# reinitializing the HTTP client on every request.
llm = ChatMistralAI(
    model="mistral-small-latest",
    api_key=os.getenv("MISTRAL_API_KEY"),
)

# Minimum cosine similarity required to treat a retrieval as trustworthy.
# Below this, we short-circuit before calling the LLM to avoid generating
# an answer grounded in irrelevant context. Value is a starting heuristic —
# tune against real query logs once available.
CONFIDENCE_THRESHOLD = 0.3


def search_chunks(query: str, top_k: int = 3):
    """
    Vector search over the document collection for the given query.

    Returns the top_k closest chunks by cosine similarity. This is a
    dense-only baseline; hybrid (BM25 + dense) retrieval and reranking
    are planned as a follow-up improvement.
    """
    query_vec = embedding_model.encode(query).tolist()
    return qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
    ).points


def generate_answer(query: str, search_results):
    """
    Produces a context-grounded answer from retrieved chunks.

    Two guardrails against hallucination:
    1. If no chunks are retrieved, or the top match falls below
       CONFIDENCE_THRESHOLD, we return a fixed "I don't know" response
       without invoking the LLM.
    2. The prompt itself instructs the model to say "I don't know"
       explicitly if the provided context is insufficient, in case a
       borderline-confidence chunk still doesn't fully answer the query.

    Returns (answer_text, confidence_score).
    """
    if not search_results:
        return "I don't know. No relevant information was found.", 0.0

    top_score = search_results[0].score
    if top_score < CONFIDENCE_THRESHOLD:
        return (
            "I don't know. I couldn't find relevant information in the uploaded documents.",
            top_score,
        )

    context = "\n\n".join(result.payload["text"] for result in search_results)

    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say exactly: "I don't know."

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content, top_score
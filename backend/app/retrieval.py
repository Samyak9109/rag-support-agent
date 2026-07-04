import os
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_mistralai import ChatMistralAI
from app.ingestion import embedding_model, qdrant_client, COLLECTION_NAME

# Single shared LLM client, instantiated once at module load to avoid
# reinitializing the HTTP client on every request.
llm = ChatMistralAI(
    model="mistral-small-latest",
    api_key=os.getenv("MISTRAL_API_KEY"),
)

# Cross-encoder reranker: scores (query, chunk) pairs jointly, far more
# accurate than comparing pre-computed embedding vectors. Only run on a
# small candidate set post-fusion since it's much slower than vector search.
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Minimum reranker score required to treat retrieval as trustworthy.
# Cross-encoder scores are unbounded logits, not 0-1 similarity, so this
# threshold is a starting heuristic — tune against real query logs.
CONFIDENCE_THRESHOLD = 0.0


def _fetch_all_chunks():
    """
    Pulls every chunk's text + id out of qdrant for BM25 indexing.

    Uses scroll() rather than search() since we want the full corpus,
    not similarity-ranked results. Acceptable at demo scale; for a large
    corpus this should be cached and refreshed on ingest instead of
    rebuilt per query.
    """
    all_points = []
    next_offset = None
    while True:
        points, next_offset = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=next_offset,
            with_payload=True,
        )
        all_points.extend(points)
        if next_offset is None:
            break
    return all_points


def _dense_search(query: str, top_k: int = 25):
    """Embedding-based similarity search — catches semantic matches."""
    query_vec = embedding_model.encode(query).tolist()
    return qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
    ).points


def _bm25_search(query: str, all_points, top_k: int = 25):
    """
    Keyword-based search over the full chunk corpus — catches exact
    term/phrase matches (error codes, product names) that dense
    embeddings can sometimes miss.
    """
    if not all_points:
        return []

    corpus = [p.payload["text"] for p in all_points]
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # pair each point with its bm25 score, sort descending, take top_k
    scored = sorted(zip(all_points, scores), key=lambda x: x[1], reverse=True)
    return [point for point, score in scored[:top_k]]


def _reciprocal_rank_fusion(dense_results, bm25_results, k: int = 60):
    """
    Merges two ranked lists into one combined ranking using Reciprocal
    Rank Fusion. RRF avoids needing to normalize incompatible score
    scales (cosine similarity vs BM25 score) — it only uses rank position.

    Formula: score(doc) = sum(1 / (k + rank)) across all lists containing it.
    k=60 is the standard default used in the original RRF paper.
    """
    fused_scores = {}
    point_lookup = {}

    for rank, point in enumerate(dense_results):
        point_lookup[point.id] = point
        fused_scores[point.id] = fused_scores.get(point.id, 0) + 1 / (k + rank + 1)

    for rank, point in enumerate(bm25_results):
        point_lookup[point.id] = point
        fused_scores[point.id] = fused_scores.get(point.id, 0) + 1 / (k + rank + 1)

    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return [point_lookup[pid] for pid in ranked_ids]


def _rerank(query: str, candidates, top_k: int = 5):
    """
    Cross-encoder reranking: scores each (query, chunk) pair jointly for
    higher precision than the embedding-similarity-based fusion ranking.

    Returns a list of (point, score) tuples rather than mutating the point
    objects directly — qdrant's point objects are pydantic models with a
    fixed schema and don't allow attaching arbitrary new attributes.
    """
    if not candidates:
        return []

    pairs = [(query, c.payload["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [(point, float(score)) for point, score in scored[:top_k]]


def search_chunks(query: str, top_k: int = 5):
    """
    Full hybrid retrieval pipeline: dense + BM25 -> RRF fusion -> rerank.

    Returns a list of (point, rerank_score) tuples for the final top_k chunks.
    """
    all_points = _fetch_all_chunks()

    dense_results = _dense_search(query, top_k=25)
    bm25_results = _bm25_search(query, all_points, top_k=25)

    fused = _reciprocal_rank_fusion(dense_results, bm25_results)
    return _rerank(query, fused[:20], top_k=top_k)


def generate_answer(query: str, search_results):
    """
    Produces a context-grounded answer from retrieved (point, score) tuples.

    Guardrails against hallucination:
    1. No results, or top reranker score below CONFIDENCE_THRESHOLD ->
       fixed "I don't know" response, no LLM call made.
    2. Prompt also instructs the model to say "I don't know" explicitly
       if the provided context is insufficient, as a second line of defense.

    Returns (answer_text, confidence_score).
    """
    if not search_results:
        return "I don't know. No relevant information was found.", 0.0

    top_score = search_results[0][1]
    if top_score < CONFIDENCE_THRESHOLD:
        return (
            "I don't know. I couldn't find relevant information in the uploaded documents.",
            top_score,
        )

    context = "\n\n".join(point.payload["text"] for point, score in search_results)

    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say exactly: "I don't know."

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content, top_score
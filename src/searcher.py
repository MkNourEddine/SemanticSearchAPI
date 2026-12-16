# Online Semantic Search API - Search Logic
# Performs FAISS search with hybrid scoring (similarity + recency)

import logging
import time
from typing import List

import numpy as np

from .loader import artifact_loader
from .config import DEFAULT_TOP_K, MAX_TOP_K
from .schemas import SearchResult

logger = logging.getLogger(__name__)

# Maximum age in seconds for recency calculation (7 days)
MAX_AGE_SECONDS = 7 * 24 * 60 * 60


def search(
    embedding: List[float],
    top_k: int = DEFAULT_TOP_K,
    recency_weight: float = 0.2
) -> List[SearchResult]:
    """
    Perform semantic search with hybrid scoring (similarity + recency).
    
    Args:
        embedding: Pre-computed L2-normalized embedding vector (dimension must match the FAISS index)
        top_k: Number of results to return
        recency_weight: Weight for recency (0=pure similarity, 1=pure recency)
        
    Returns:
        List of SearchResult objects with key, source, title, score
    """
    if not artifact_loader.is_ready():
        raise RuntimeError("Artifacts not loaded. Server not ready.")
    
    # Validate embedding dimension against the loaded FAISS index
    expected_dim = artifact_loader.index.d
    if len(embedding) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: got {len(embedding)}, "
            f"expected {expected_dim} (must match FAISS index)"
        )
    
    # Validate top_k
    top_k = min(max(1, top_k), MAX_TOP_K)
    
    # Convert embedding to numpy array
    query_vector = np.array([embedding], dtype=np.float32)
    
    # Perform FAISS search
    # Request extra results for hybrid re-ranking
    search_k = min(top_k * 3, artifact_loader.index.ntotal)
    
    logger.debug(f"Searching FAISS index with top_k={search_k}")
    scores, faiss_ids = artifact_loader.index.search(query_vector, search_k)
    
    # Flatten results (single query vector)
    scores = scores[0]
    faiss_ids = faiss_ids[0]
    
    # Map FAISS IDs to metadata and calculate hybrid scores
    now = time.time()
    seen_keys = set()
    results = []
    
    for similarity_score, faiss_id in zip(scores, faiss_ids):
        if faiss_id == -1:  # FAISS returns -1 for empty slots
            continue
        
        metadata = artifact_loader.get_metadata_by_faiss_id(faiss_id)
        if not metadata:
            logger.warning(f"No metadata for FAISS ID: {faiss_id}")
            continue
        
        key = metadata.get("key", str(faiss_id))
        
        # Deduplicate by key
        if key in seen_keys:
            continue
        seen_keys.add(key)
        
        # Calculate recency score (1.0 = just now, 0.0 = 7+ days old)
        date_received = metadata.get("dateReceived", 0)
        if date_received > 0:
            age_seconds = max(0, now - date_received)
            recency_score = max(0, 1 - (age_seconds / MAX_AGE_SECONDS))
        else:
            recency_score = 0.0  # No date = no recency boost
        
        # Calculate hybrid score
        # Normalize similarity to 0-1 range (cosine similarity can be -1 to 1)
        normalized_similarity = (float(similarity_score) + 1) / 2
        hybrid_score = (1 - recency_weight) * normalized_similarity + recency_weight * recency_score
        
        results.append({
            "faiss_id": int(faiss_id),
            "score": hybrid_score,
            "key": key,
            "source": metadata.get("source", ""),
            "title": metadata.get("title", ""),
            "dateReceived": date_received
        })
    
    # Sort by hybrid score (descending)
    results.sort(key=lambda x: -x["score"])
    
    # Take top_k after re-ranking
    results = results[:top_k]
    
    # Convert to SearchResult objects
    search_results = [
        SearchResult(
            key=r["key"],
            source=r["source"],
            title=r["title"],
            score=r["score"],
            dateReceived=r["dateReceived"]
        )
        for r in results
    ]
    
    logger.info(f"Search returned {len(search_results)} results (recency_weight={recency_weight})")
    return search_results

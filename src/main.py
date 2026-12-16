# Online Semantic Search API - FastAPI Application

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import AUTH_ENABLED
from .loader import artifact_loader
from .encoder import text_encoder
from .searcher import search
from .auth import get_current_token
from .schemas import SearchRequest, TextSearchRequest, SearchResponse, HealthResponse, RestartResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Starts background loading of artifacts - server responds immediately.
    """
    logger.info("=" * 60)
    logger.info("STARTING SEMANTIC SEARCH API")
    logger.info("=" * 60)
    
    # Start loading in background - don't block server startup
    artifact_loader.start_background_loading()
    logger.info(f"Authentication: {'ENABLED' if AUTH_ENABLED else 'DISABLED'}")
    logger.info("Server ready - artifacts loading in background")
    logger.info("=" * 60)
    
    yield
    
    logger.info("Shutting down Semantic Search API")


# Create FastAPI application
app = FastAPI(
    title="Multilingual Semantic Search API",
    description="Production-ready semantic search for multilingual news articles. Supports both pre-computed embeddings and server-side text queries.",
    version="2.1.0",
    lifespan=lifespan
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check API health and artifact status.
    No authentication required.
    
    Status values:
    - loading: Artifacts are being loaded in background
    - healthy: All artifacts loaded, ready for search
    - error: Loading failed, see error field for details
    - not_started: Loading has not started yet
    """
    return HealthResponse(
        status=artifact_loader.get_status(),
        index_vectors=artifact_loader.index.ntotal if artifact_loader.index else 0,
        index_dimension=artifact_loader.index.d if artifact_loader.index else None,
        metadata_entries=len(artifact_loader.metadata) if artifact_loader.metadata else 0,
        error=artifact_loader.get_error()
    )


@app.post("/restart", response_model=RestartResponse, tags=["System"])
async def restart_index(token: str = Depends(get_current_token)):
    """
    Re-download FAISS index and metadata from Azure Blob Storage.
    Call this endpoint after the indexer function completes.
    
    Requires Bearer token authentication.
    """
    # Prevent restart while initial loading is in progress
    if artifact_loader._loading:
        raise HTTPException(status_code=503, detail="Artifacts are still loading, please wait")
    
    try:
        logger.info("Restart request received - reloading index and metadata")
        artifact_loader.reload_index()
        
        return RestartResponse(
            status="success",
            message="Index and metadata reloaded successfully",
            index_vectors=artifact_loader.index.ntotal if artifact_loader.index else 0,
            index_dimension=artifact_loader.index.d if artifact_loader.index else None,
            metadata_entries=len(artifact_loader.metadata) if artifact_loader.metadata else 0
        )
        
    except Exception as e:
        logger.error(f"Failed to reload index: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to reload index: {str(e)}")


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search_articles(
    request: SearchRequest,
    token: str = Depends(get_current_token)
):
    """
    Search for news articles using a pre-computed embedding vector.
    
    The client is responsible for encoding the headline using the same
    sentence-transformer model as the indexer (via Transformers.js in the browser).
    The embedding must be an L2-normalized float32 vector whose dimension
    matches the loaded FAISS index.
    
    Results are sorted by hybrid score (similarity + recency).
    Returns key, source, title, and score for each result.
    
    Requires Bearer token authentication.
    """
    try:
        results = search(
            embedding=request.embedding,
            top_k=request.top_k,
            recency_weight=request.recency_weight
        )
        
        return SearchResponse(results=results)
        
    except ValueError as e:
        logger.warning(f"Invalid embedding: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected search error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/search/text", response_model=SearchResponse, tags=["Search"])
async def search_articles_by_text(
    request: TextSearchRequest,
    token: str = Depends(get_current_token)
):
    """
    Search for news articles using a plain text query.
    
    The API generates the embedding vector server-side using sentence-transformers
    (paraphrase-multilingual-MiniLM-L12-v2) and performs FAISS similarity search.
    
    Results are sorted by hybrid score (similarity + recency).
    Returns key, source, title, score, and dateReceived for each result.
    
    Requires Bearer token authentication.
    """
    try:
        embedding = text_encoder.encode_text(request.text)
        results = search(
            embedding=embedding,
            top_k=request.top_k,
            recency_weight=request.recency_weight
        )
        
        return SearchResponse(results=results)
        
    except ValueError as e:
        logger.warning(f"Invalid text search request: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected text search error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


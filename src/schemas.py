# Online Semantic Search API - Pydantic Schemas

from typing import List, Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request schema for search endpoint - receives a pre-computed embedding."""
    embedding: List[float] = Field(
        ...,
        min_length=1,
        description="Pre-computed embedding vector (L2-normalized, dimension must match the FAISS index)"
    )
    top_k: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of results to return"
    )
    recency_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Weight for recency in hybrid scoring (0=pure similarity, 1=pure recency)"
    )
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "embedding": [0.023, -0.14, 0.056] + [0.0] * 381,
                    "top_k": 20
                }
            ]
        }
    }


class TextSearchRequest(BaseModel):
    """Request schema for text search endpoint - receives plain text and computes embedding server-side."""
    text: str = Field(
        ...,
        min_length=1,
        description="Text query to encode and perform semantic search on"
    )
    top_k: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of results to return"
    )
    recency_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Weight for recency in hybrid scoring (0=pure similarity, 1=pure recency)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Oil prices rise amid global tensions",
                    "top_k": 20,
                    "recency_weight": 0.2
                }
            ]
        }
    }



class SearchResult(BaseModel):
    """Individual search result with metadata."""
    key: str = Field(..., description="Article key (base64 encoded URL)")
    source: str = Field(..., description="Article source")
    title: str = Field(..., description="Article title")
    score: float = Field(..., description="Hybrid score (similarity + recency)")
    dateReceived: int = Field(..., description="Unix timestamp when article was received")


class SearchResponse(BaseModel):
    """Response schema for search endpoint - list of articles with metadata."""
    results: List[SearchResult] = Field(..., description="List of matching articles with metadata")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "results": [
                        {
                            "key": "aHR0cHM6Ly...",
                            "source": "lesoir",
                            "title": "Breaking news headline",
                            "score": 0.95
                        }
                    ]
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    status: str
    index_vectors: int
    index_dimension: Optional[int] = None
    metadata_entries: int
    error: Optional[str] = None


class RestartResponse(BaseModel):
    """Response schema for restart endpoint."""
    status: str
    message: str
    index_vectors: int
    index_dimension: Optional[int] = None
    metadata_entries: int

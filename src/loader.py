# Online Semantic Search API - Artifact Loaders
# Loads FAISS index and metadata from Azure Blob Storage

import json
import logging
import os
import time
import threading
from typing import Dict, Any, Optional

import faiss

from .config import (
    FAISS_INDEX_PATH, METADATA_PATH, OUTPUT_DIR,
    BLOB_CONNECTION_STRING, BLOB_CONTAINER_NAME
)

logger = logging.getLogger(__name__)

# Cache duration in seconds (30 minutes)
CACHE_MAX_AGE_SECONDS = 30 * 60


class ArtifactLoader:
    """Loads and holds all artifacts for search operations."""
    
    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: Optional[Dict[str, Dict[str, Any]]] = None
        
        # Background loading state
        self._loading: bool = False
        self._load_error: Optional[str] = None
        self._load_thread: Optional[threading.Thread] = None
    
    def start_background_loading(self) -> None:
        """Start loading artifacts in a background thread."""
        if self._loading or self.is_ready():
            return
        
        self._loading = True
        self._load_error = None
        self._load_thread = threading.Thread(target=self._background_load, daemon=True)
        self._load_thread.start()
        logger.info("Started background artifact loading")
    
    def _background_load(self) -> None:
        """Background thread function to load all artifacts."""
        try:
            self.load_all()
            logger.info("Background loading completed successfully")
        except Exception as e:
            self._load_error = str(e)
            logger.error(f"Background loading failed: {e}")
        finally:
            self._loading = False
    
    def get_status(self) -> str:
        """Get current loading status."""
        if self._load_error:
            return "error"
        if self._loading:
            return "loading"
        if self.is_ready():
            return "healthy"
        return "not_started"
    
    def get_error(self) -> Optional[str]:
        """Get loading error message if any."""
        return self._load_error
    
    def _is_cache_valid(self) -> bool:
        """Check if local cache files exist and are less than 30 minutes old."""
        if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
            return False
        
        # Check age of FAISS index file
        file_age = time.time() - os.path.getmtime(FAISS_INDEX_PATH)
        
        if file_age < CACHE_MAX_AGE_SECONDS:
            logger.info(f"Local cache is {file_age:.0f}s old (< {CACHE_MAX_AGE_SECONDS}s), skipping download")
            return True
        
        logger.info(f"Local cache is {file_age:.0f}s old (>= {CACHE_MAX_AGE_SECONDS}s), will download fresh")
        return False
    
    def download_from_blob(self, force: bool = False) -> None:
        """Download FAISS index and metadata from Azure Blob Storage.
        
        Args:
            force: If True, download even if cache is valid (used by restart endpoint)
        """
        if not BLOB_CONNECTION_STRING:
            logger.warning("BLOB_CONNECTION_STRING not set, skipping blob download")
            return
        
        # Skip download if cache is valid (unless forced)
        if not force and self._is_cache_valid():
            return
        
        logger.info("Downloading artifacts from Azure Blob Storage...")
        
        try:
            from azure.storage.blob import BlobServiceClient
            
            blob_service = BlobServiceClient.from_connection_string(BLOB_CONNECTION_STRING)
            container = blob_service.get_container_client(BLOB_CONTAINER_NAME)
            
            # Download FAISS index
            logger.info("Downloading faiss_index.bin...")
            blob_client = container.get_blob_client("faiss_index.bin")
            with open(FAISS_INDEX_PATH, "wb") as f:
                download_stream = blob_client.download_blob()
                f.write(download_stream.readall())
            logger.info(f"Downloaded faiss_index.bin to {FAISS_INDEX_PATH}")
            
            # Download metadata
            logger.info("Downloading metadata.json...")
            blob_client = container.get_blob_client("metadata.json")
            with open(METADATA_PATH, "wb") as f:
                download_stream = blob_client.download_blob()
                f.write(download_stream.readall())
            logger.info(f"Downloaded metadata.json to {METADATA_PATH}")
            
        except Exception as e:
            logger.error(f"Failed to download from blob: {e}")
            raise
    
    def load_all(self) -> None:
        """Download from blob storage and load all artifacts."""
        # First download from blob storage
        self.download_from_blob()
        
        # Then load artifacts (no model loading needed - embeddings come from client)
        self.load_faiss_index()
        self.load_metadata()
    
    def reload_index(self) -> None:
        """Re-download and reload FAISS index and metadata (called on restart)."""
        logger.info("Reloading FAISS index and metadata...")
        self.download_from_blob(force=True)  # Force download, ignore cache age
        self.load_faiss_index()
        self.load_metadata()
        logger.info("Index and metadata reloaded successfully")
    
    def load_faiss_index(self) -> None:
        """Load FAISS index from disk (read-only)."""
        logger.info(f"Loading FAISS index from: {FAISS_INDEX_PATH}")
        
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")
        
        # Use memory-mapped read-only mode for faster loading and lower memory usage
        self.index = faiss.read_index(
            str(FAISS_INDEX_PATH), 
            faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
        )
        logger.info(f"FAISS index loaded: {self.index.ntotal} vectors")
    
    def load_metadata(self) -> None:
        """Load metadata mapping from JSON."""
        logger.info(f"Loading metadata from: {METADATA_PATH}")
        
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")
        
        with open(METADATA_PATH, 'r', encoding='utf-8-sig') as f:
            self.metadata = json.load(f)
        
        logger.info(f"Metadata loaded: {len(self.metadata)} entries")
    
    def get_metadata_by_faiss_id(self, faiss_id: int) -> Optional[Dict[str, Any]]:
        """Get article metadata by FAISS ID."""
        return self.metadata.get(str(faiss_id))
    
    def is_ready(self) -> bool:
        """Check if all artifacts are loaded."""
        return (
            self.index is not None and
            self.metadata is not None
        )


# Global singleton instance
artifact_loader = ArtifactLoader()

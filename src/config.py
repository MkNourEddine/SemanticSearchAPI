# Online Semantic Search API - Configuration

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent.parent

# Output directory - use env var for Azure, fallback to local
# Azure App Service: /home/site/wwwroot/output
# Local: ./output
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output")))

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Artifact paths
FAISS_INDEX_PATH = OUTPUT_DIR / "faiss_index.bin"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

# Azure Blob Storage Configuration
BLOB_CONNECTION_STRING = os.getenv("BLOB_CONNECTION_STRING", "")
BLOB_CONTAINER_NAME = os.getenv("BLOB_CONTAINER_NAME", "semantic-search")

# Authentication configuration
API_TOKEN = os.getenv("API_TOKEN", "")
AUTH_ENABLED = os.getenv("AUTH_ENABLED", "true").lower() == "true"

# Search defaults
DEFAULT_TOP_K = 20
MAX_TOP_K = 100

# Model configuration (for server-side text embedding generation)
MODEL_NAME = os.getenv("MODEL_NAME", "paraphrase-multilingual-MiniLM-L12-v2")
DEVICE = os.getenv("DEVICE", "cpu")
# Semantic Search API

Production-ready FastAPI application for multilingual semantic search over news articles. Downloads FAISS index from Azure Blob Storage and provides real-time search.

## Architecture

```
Azure Blob Storage                    Client Applications
       │                                      │
       │ faiss_index.bin                      │ POST /search
       │ metadata.json                        │ POST /restart
       ▼                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Semantic Search API (FastAPI)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │ Blob         │  │ FAISS        │  │ SentenceTransformer  │   │
│  │ Download     │→ │ Index        │→ │ Query Encoder        │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Features

- **Blob Storage Integration**: Downloads index on startup
- **Hot Reload**: `/restart` endpoint for index updates without restart
- **Multilingual Search**: Supports queries in any language
- **Hybrid Scoring**: Combine semantic similarity with article recency
- **Bearer Token Auth**: Secure API access
- **Query Aggregation**: Multiple queries averaged for better results

## API Endpoints

### `GET /health`
Health check (no auth required)

```json
{
  "status": "healthy",
  "index_vectors": 53009,
  "metadata_entries": 53009,
  "model_loaded": true
}
```

### `POST /search`
Search articles (requires auth)

**Request:**
```json
{
  "queries": ["oil prices rise", "ارتفاع أسعار النفط"],
  "top_k": 20,
  "recency_weight": 0.2
}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `queries` | string[] | required | Search queries (multilingual) |
| `top_k` | int | 20 | Number of results (1-100) |
| `recency_weight` | float | 0.2 | Recency weight (0=similarity only, 1=recency only) |

**Response:**
```json
{
  "results": [
    {
      "key": "aHR0cHM6Ly...",
      "source": "theobjective",
      "title": "Oil prices surge amid global tensions",
      "score": 0.92,
      "dateReceived": 1736373727
    }
  ]
}
```

### `POST /restart`
Reload index from Blob Storage (requires auth)

```json
{
  "status": "success",
  "message": "Index and metadata reloaded successfully",
  "index_vectors": 53009,
  "metadata_entries": 53009
}
```

## Project Structure

```
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── auth.py              # Bearer token authentication
│   ├── config.py            # Configuration settings
│   ├── encoder.py           # Query embedding
│   ├── loader.py            # Blob download + artifact loading
│   ├── main.py              # FastAPI application
│   ├── schemas.py           # Pydantic models
│   └── searcher.py          # FAISS search logic
└── output/                  # Local index cache
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `BLOB_CONNECTION_STRING` | Azure Storage connection string | ✅ |
| `BLOB_CONTAINER_NAME` | Container name (default: `semantic-search`) | ❌ |
| `API_TOKEN` | Bearer token for authentication | ✅ |
| `AUTH_ENABLED` | Enable authentication (default: `true`) | ❌ |
| `OUTPUT_DIR` | Local cache directory | ❌ |

## Deployment

### Azure App Service

```bash
# Create App Service
az webapp create \
  --resource-group <rg-name> \
  --plan <plan-name> \
  --name <app-name> \
  --runtime "PYTHON:3.10"

# Configure startup command
az webapp config set \
  --resource-group <rg-name> \
  --name <app-name> \
  --startup-file "gunicorn -w 2 -k uvicorn.workers.UvicornWorker src.main:app"

# Deploy with ZIP
zip -r deploy.zip . -x "venv/*" -x ".git/*" -x "__pycache__/*"
az webapp deployment source config-zip \
  --resource-group <rg-name> \
  --name <app-name> \
  --src deploy.zip

# Set environment variables
az webapp config appsettings set \
  --resource-group <rg-name> \
  --name <app-name> \
  --settings \
    BLOB_CONNECTION_STRING="<connection-string>" \
    API_TOKEN="<token>"
```

### Docker

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
RUN mkdir -p output

EXPOSE 8000
CMD ["gunicorn", "-w", "2", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000", "src.main:app"]
```

## Local Development

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Create .env file
echo "BLOB_CONNECTION_STRING=..." > .env
echo "API_TOKEN=your-token" >> .env
echo "AUTH_ENABLED=false" >> .env  # Disable auth for local dev

# Run server
uvicorn src.main:app --reload
```

## Search Flow

1. **Encode Queries**: Each query → L2-normalized embedding
2. **Aggregate**: Average of all query embeddings
3. **FAISS Search**: Inner product similarity search
4. **Map Results**: FAISS IDs → metadata (key, source, title, dateReceived)
5. **Hybrid Scoring**: `score = (1 - recency_weight) × similarity + recency_weight × recency`
6. **Sort**: By hybrid score DESC
7. **Return**: Top K results with full metadata

### Hybrid Scoring

The `recency_weight` parameter controls the balance:
- `0.0`: Pure semantic similarity (ignore publication date)
- `0.2`: 80% similarity + 20% recency (default)
- `0.5`: Equal weight to both
- `1.0`: Pure recency (newest articles first)

Recency score: Articles within 7 days get 0-1 score based on age.

## Authentication

All endpoints except `/health` require Bearer token:

```bash
curl -X POST https://api.example.com/search \
  -H "Authorization: Bearer your-token" \
  -H "Content-Type: application/json" \
  -d '{"queries": ["breaking news"], "top_k": 10}'
```

## Performance

- **Index Loading**: Memory-mapped for fast startup
- **Model Caching**: Saved to `output/` to avoid re-download
- **Parallel Upload**: 4 concurrent connections for Blob operations

## License

Proprietary

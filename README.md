# Face Embedding Service

Production-ready face embedding service using InsightFace for face recognition.

## Features

- 512-dimensional face embeddings using InsightFace `buffalo_l` model
- Accepts base64-encoded images or image URLs
- Face quality score based on detection confidence
- Optimized for Fly.io deployment

## API Endpoints

| Endpoint  | Method | Description        |
| --------- | ------ | ------------------ |
| `/`       | GET    | Service info       |
| `/health` | GET    | Health check       |
| `/embed`  | POST   | Generate embedding |

### POST /embed

**Request:**

```json
{
  "image_base64": "base64-encoded-image-data",
  "pose": "FRONT"
}
```

**Response:**

```json
{
  "embedding": [0.123, -0.456, ...],
  "quality_score": 0.95,
  "face_detected": true,
  "face_count": 1,
  "message": "Successfully extracted embedding for FRONT pose"
}
```

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
python main.py
```

## Deploy to Fly.io

```bash
# Login to Fly.io
flyctl auth login

# First-time deployment (creates app)
flyctl launch

# Subsequent deployments
flyctl deploy

# View logs
flyctl logs
```

## Configuration

Edit `fly.toml` to change:

- `app` - Your app name
- `primary_region` - Deploy region (sin, bom, iad, etc.)
- `[[vm]].memory` - RAM allocation (2GB minimum for InsightFace)

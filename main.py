"""
Face Embedding Service - Production Version
FastAPI service using InsightFace for real face embeddings
Designed for Fly.io deployment
"""

import os
import io
import base64
import logging
from typing import Optional
from contextlib import asynccontextmanager

import cv2
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import insightface
from insightface.app import FaceAnalysis

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global face analysis model
face_app: Optional[FaceAnalysis] = None


def load_insightface_model():
    """Load InsightFace model"""
    global face_app
    try:
        logger.info("Loading InsightFace model (buffalo_l)...")
        face_app = FaceAnalysis(
            name="buffalo_l",
            root=os.environ.get("INSIGHTFACE_MODEL_DIR", "~/.insightface"),
            providers=["CPUExecutionProvider"]
        )
        face_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to load InsightFace model: {e}")
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - load model on startup"""
    load_insightface_model()
    yield
    logger.info("Shutting down embedding service")


app = FastAPI(
    title="Face Embedding Service",
    description="Generate face embeddings using InsightFace",
    version="2.0.0",
    lifespan=lifespan
)

# CORS - allow all origins for API access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmbeddingRequest(BaseModel):
    """Request model - accepts base64 image or URL"""
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    pose: str


class EmbeddingResponse(BaseModel):
    """Response model with embedding and metadata"""
    embedding: list
    quality_score: float
    face_detected: bool
    face_count: int = 1
    message: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    insightface_loaded: bool
    version: str = "2.0.0"


def decode_image(image_base64: Optional[str] = None, image_url: Optional[str] = None) -> np.ndarray:
    """Decode image from base64 or download from URL"""
    try:
        if image_base64:
            # Remove data URL prefix if present
            if "," in image_base64:
                image_base64 = image_base64.split(",")[1]
            
            image_data = base64.b64decode(image_base64)
            nparr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
        elif image_url:
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()
            nparr = np.frombuffer(response.content, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            raise ValueError("No image provided")
        
        if img is None:
            raise ValueError("Failed to decode image")
            
        return img
        
    except Exception as e:
        logger.error(f"Image decode error: {e}")
        raise ValueError(f"Failed to decode image: {str(e)}")


def extract_embedding(img: np.ndarray) -> tuple:
    """Extract face embedding from image using InsightFace"""
    global face_app
    
    if face_app is None:
        raise RuntimeError("InsightFace model not loaded")
    
    # Detect faces
    faces = face_app.get(img)
    
    if len(faces) == 0:
        return None, 0.0, 0
    
    # Use the largest/most prominent face
    largest_face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    
    # Get embedding (512-dimensional vector)
    embedding = largest_face.embedding.tolist()
    
    # Quality score based on detection confidence
    quality_score = float(largest_face.det_score)
    
    return embedding, quality_score, len(faces)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for Fly.io"""
    return HealthResponse(
        status="ok" if face_app is not None else "degraded",
        insightface_loaded=face_app is not None
    )


@app.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(request: EmbeddingRequest):
    """Generate face embedding from image"""
    
    # Validate input
    if not request.image_base64 and not request.image_url:
        raise HTTPException(
            status_code=400,
            detail="Either image_base64 or image_url must be provided"
        )
    
    # Validate pose
    valid_poses = ['FRONT', 'LEFT', 'RIGHT', 'UP', 'DOWN']
    if request.pose not in valid_poses:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid pose. Must be one of {valid_poses}"
        )
    
    # Check if model is loaded
    if face_app is None:
        raise HTTPException(
            status_code=503,
            detail="InsightFace model not loaded. Service starting up."
        )
    
    try:
        # Decode image
        img = decode_image(request.image_base64, request.image_url)
        logger.info(f"Processing image for pose: {request.pose}, shape: {img.shape}")
        
        # Extract embedding
        embedding, quality_score, face_count = extract_embedding(img)
        
        if embedding is None:
            return EmbeddingResponse(
                embedding=[],
                quality_score=0.0,
                face_detected=False,
                face_count=0,
                message="No face detected in image"
            )
        
        return EmbeddingResponse(
            embedding=embedding,
            quality_score=round(quality_score, 4),
            face_detected=True,
            face_count=face_count,
            message=f"Successfully extracted embedding for {request.pose} pose"
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Embedding extraction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding extraction failed: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with service info"""
    return {
        "service": "Face Embedding Service",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "embed": "/embed (POST)"
        }
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting Face Embedding Service on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)

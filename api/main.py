"""
FastAPI REST API untuk Intelligent Ticket Routing
"""

import logging
import pickle
import pandas as pd
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import *
from preprocess import MultilingualTextCleaner, LabelPreprocessor
from feature_extractor import DeepFeatureExtractor
from train import ModelTrainer

# ============================================================
# INIT
# ============================================================
app = FastAPI(
    title="Intelligent Ticket Routing API",
    description="Prediksi priority, queue, type, dan tags untuk tickets",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger(__name__)
predictor = None

# ============================================================
# MODELS
# ============================================================
class TicketInput(BaseModel):
    """Input untuk ticket prediction"""
    subject: str
    body: str
    language: Optional[str] = None

class PredictionOutput(BaseModel):
    """Output prediksi"""
    priority: dict
    queue: dict
    type: dict
    tags: List[str]
    sla: str
    timestamp: str

# ============================================================
# PREDICTOR CLASS
# ============================================================
class TicketPredictor:
    """Predict tickets"""
    
    def __init__(self):
        """Init predictor"""
        logging.info("🚀 Initializing Predictor...")
        
        self.text_cleaner = MultilingualTextCleaner()
        
        self.vectorizer = DeepFeatureExtractor()
        
        self.label_processor = LabelPreprocessor()
        self.label_processor.load(LABEL_ENCODER_PATH)
        
        with open(MULTI_LABEL_BINARIZER_PATH, 'rb') as f:
            self.mlb = pickle.load(f)
        
        self.models = {}
        self.models['priority'] = ModelTrainer()
        self.models['priority'].load(PRIORITY_MODEL_PATH)
        
        self.models['queue'] = ModelTrainer()
        self.models['queue'].load(QUEUE_MODEL_PATH)
        
        self.models['type'] = ModelTrainer()
        self.models['type'].load(TYPE_MODEL_PATH)
        
        self.models['tags'] = ModelTrainer()
        self.models['tags'].load(TAG_MODEL_PATH)
        
        logging.info("✅ Predictor ready!")
    
    def predict(self, subject: str, body: str, language: Optional[str] = None) -> dict:
        """Predict untuk ticket"""
        
        # Combine & clean
        combined = f"{subject} {body}".strip()
        cleaned = self.text_cleaner.clean_text(combined, language)
        
        if len(cleaned) < TEXT_CONFIG['min_length']:
            return self._get_default_prediction()
        
        # Prepare dataframe for metadata extraction
        df_input = pd.DataFrame([{
            'subject': subject,
            'body': body,
            'language': language or self.text_cleaner.detect_language(combined),
            'combined_text': combined
        }])
        
        # Extract features (embeddings + metadata)
        features = self.vectorizer.transform_combined(pd.Series([cleaned]), df_input)
        # Predict
        predictions = {}
        
        # Priority
        pred_idx = self.models['priority'].predict(features)[0]
        pred_proba = self.models['priority'].predict_proba(features)
        predictions['priority'] = {
            'class': self.label_processor.get_classes('priority')[pred_idx],
            'confidence': float(pred_proba[0].max()),
        }
        
        # Queue
        pred_idx = self.models['queue'].predict(features)[0]
        pred_proba = self.models['queue'].predict_proba(features)
        predictions['queue'] = {
            'class': self.label_processor.get_classes('queue')[pred_idx],
            'confidence': float(pred_proba[0].max()),
        }
        
        # Type
        pred_idx = self.models['type'].predict(features)[0]
        pred_proba = self.models['type'].predict_proba(features)
        predictions['type'] = {
            'class': self.label_processor.get_classes('type')[pred_idx],
            'confidence': float(pred_proba[0].max()),
        }
        
        # Tags
        tags_pred = self.models['tags'].predict(features)
        predicted_tags = self.mlb.inverse_transform(tags_pred)[0]
        predictions['tags'] = list(predicted_tags)
        
        # SLA
        predictions['sla'] = SLA_MAPPING.get(predictions['priority']['class'], 'Unknown')
        
        return predictions
    
    def _get_default_prediction(self) -> dict:
        """Default prediction"""
        return {
            'priority': {'class': 'medium', 'confidence': 0.0},
            'queue': {'class': 'Other', 'confidence': 0.0},
            'type': {'class': 'Request', 'confidence': 0.0},
            'tags': [],
            'sla': '4 hours',
            'error': 'Insufficient text'
        }

# ============================================================
# STARTUP
# ============================================================
@app.on_event("startup")
async def startup_event():
    """Init pada startup"""
    global predictor
    logging.info("🚀 Starting API...")
    
    try:
        predictor = TicketPredictor()
        logging.info("✅ API ready!")
    except Exception as e:
        logging.error(f"❌ Startup error: {e}")
        raise

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Intelligent Ticket Routing System",
        "version": "2.0.0",
        "status": "online"
    }

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict", response_model=PredictionOutput)
async def predict_ticket(ticket: TicketInput):
    """Predict single ticket"""
    if predictor is None:
        raise HTTPException(status_code=500, detail="Predictor not initialized")
    
    try:
        result = predictor.predict(
            subject=ticket.subject,
            body=ticket.body,
            language=ticket.language
        )
        result['timestamp'] = datetime.now().isoformat()
        return PredictionOutput(**result)
    
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True
    )

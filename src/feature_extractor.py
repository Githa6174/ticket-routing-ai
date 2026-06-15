"""
Feature Extraction - Deep Learning Multilingual Embeddings + Feature Engineering
"""

import pandas as pd
import numpy as np
import re
import logging
from typing import Tuple, Optional
from pathlib import Path
from config import LOGGING_CONFIG

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    pass

logging.basicConfig(
    level=LOGGING_CONFIG['level'],
    format=LOGGING_CONFIG['format']
)
logger = logging.getLogger(__name__)

# ============================================================
# URGENCY & KEYWORD FEATURES
# ============================================================
URGENCY_KEYWORDS_EN = [
    'urgent', 'immediately', 'asap', 'critical', 'emergency', 'down', 'outage',
    'crash', 'failure', 'broken', 'not working', 'cannot access', 'blocked',
    'severe', 'major', 'production', 'deadline', 'escalat'
]
URGENCY_KEYWORDS_DE = [
    'dringend', 'sofort', 'kritisch', 'notfall', 'ausfall', 'absturz',
    'defekt', 'funktioniert nicht', 'blockiert', 'schwerwiegend', 'produktion'
]

REQUEST_KEYWORDS = [
    'request', 'inquiry', 'question', 'information', 'how to', 'can you',
    'would like', 'please provide', 'looking for', 'interested in',
    'anfrage', 'frage', 'information', 'wie kann'
]

PROBLEM_KEYWORDS = [
    'problem', 'issue', 'error', 'bug', 'slow', 'intermittent', 'sometimes',
    'occasionally', 'recurring', 'keeps happening',
    'problem', 'fehler', 'langsam'
]

def extract_metadata_features(df: pd.DataFrame) -> np.ndarray:
    """Extract hand-crafted metadata features from raw text"""
    logger.info("🔧 Extracting metadata features...")
    
    features = []
    
    for _, row in df.iterrows():
        raw_text = str(row.get('combined_text', ''))
        raw_text_lower = raw_text.lower()
        subject = str(row.get('subject', ''))
        body = str(row.get('body', ''))
        language = str(row.get('language', 'en'))
        
        feat = []
        
        # 1. Text length features
        feat.append(len(raw_text))                         # total text length
        feat.append(len(subject))                          # subject length
        feat.append(len(body))                             # body length
        feat.append(len(raw_text.split()))                  # word count
        feat.append(1 if len(subject) > 0 else 0)          # has subject?
        
        # 2. Urgency score
        urgency_count = sum(1 for kw in URGENCY_KEYWORDS_EN if kw in raw_text_lower)
        urgency_count += sum(1 for kw in URGENCY_KEYWORDS_DE if kw in raw_text_lower)
        feat.append(urgency_count)                         # urgency keyword count
        feat.append(min(urgency_count / max(len(raw_text.split()), 1) * 100, 100))  # urgency density
        
        # 3. Request indicators
        request_count = sum(1 for kw in REQUEST_KEYWORDS if kw in raw_text_lower)
        feat.append(request_count)
        
        # 4. Problem indicators
        problem_count = sum(1 for kw in PROBLEM_KEYWORDS if kw in raw_text_lower)
        feat.append(problem_count)
        
        # 5. Punctuation features (urgency signals)
        feat.append(raw_text.count('!'))                   # exclamation marks
        feat.append(raw_text.count('?'))                   # question marks
        feat.append(sum(1 for c in raw_text if c.isupper()) / max(len(raw_text), 1))  # caps ratio
        
        # 6. Language (one-hot)
        feat.append(1 if language == 'en' else 0)
        feat.append(1 if language == 'de' else 0)
        
        # 7. Greeting/formality features
        has_greeting = 1 if any(g in raw_text_lower for g in ['dear', 'hello', 'hi ', 'sehr geehrte', 'hallo']) else 0
        feat.append(has_greeting)
        
        # 8. Subject urgency keywords
        subj_lower = subject.lower()
        subj_urgency = sum(1 for kw in ['urgent', 'critical', 'immediate', 'attention', 'important', 'dringend', 'kritisch', 'sofort'] if kw in subj_lower)
        feat.append(subj_urgency)
        
        # 9. Sentence count (more sentences = more detail)
        sent_count = max(raw_text.count('.') + raw_text.count('!') + raw_text.count('?'), 1)
        feat.append(sent_count)
        
        # 10. Average word length
        words = raw_text.split()
        avg_word_len = np.mean([len(w) for w in words]) if words else 0
        feat.append(avg_word_len)
        
        features.append(feat)
    
    result = np.array(features, dtype=np.float32)
    logger.info(f"   ✅ Metadata features shape: {result.shape}")
    return result

# ============================================================
# DEEP FEATURE EXTRACTOR
# ============================================================
class DeepFeatureExtractor:
    """Extract Features using SentenceTransformer + Metadata"""
    
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        logger.info(f"🚀 Initializing SentenceTransformer ({model_name})...")
        self.model = SentenceTransformer(model_name)
    
    def fit(self, texts: pd.Series):
        return self
        
    def transform(self, texts: pd.Series) -> np.ndarray:
        """Transform texts to embeddings only"""
        logger.info(f"🔄 Transforming {len(texts):,} texts to embeddings...")
        features = self.model.encode(texts.tolist(), show_progress_bar=True, batch_size=64)
        logger.info(f"✅ Embedding shape: {features.shape}")
        return features
    
    def transform_combined(self, texts: pd.Series, df: pd.DataFrame) -> np.ndarray:
        """Transform texts to embeddings + metadata features"""
        embeddings = self.transform(texts)
        metadata = extract_metadata_features(df)
        
        combined = np.hstack([embeddings, metadata])
        logger.info(f"✅ Combined feature shape: {combined.shape} (embedding={embeddings.shape[1]} + metadata={metadata.shape[1]})")
        return combined
        
    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        return self.transform(texts)
        
    def save(self, path: Path):
        pass
        
    def load(self, path: Path):
        pass

def extract_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    val_texts: Optional[pd.Series] = None,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    config: Optional[dict] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], DeepFeatureExtractor]:
    
    logger.info("\n" + "="*70)
    logger.info("🔧 DEEP FEATURE EXTRACTION + FEATURE ENGINEERING")
    logger.info("="*70)
    
    extractor = DeepFeatureExtractor()
    
    # If dataframes provided, use combined features
    if train_df is not None:
        X_train = extractor.transform_combined(train_texts, train_df)
        X_test = extractor.transform_combined(test_texts, test_df)
        X_val = extractor.transform_combined(val_texts, val_df) if val_texts is not None and val_df is not None else None
    else:
        X_train = extractor.transform(train_texts)
        X_test = extractor.transform(test_texts)
        X_val = extractor.transform(val_texts) if val_texts is not None else None
    
    logger.info(f"\n✅ Feature extraction complete:")
    logger.info(f"   X_train shape: {X_train.shape}")
    logger.info(f"   X_test shape: {X_test.shape}")
    if X_val is not None:
        logger.info(f"   X_val shape: {X_val.shape}")
    
    return X_train, X_test, X_val, extractor

if __name__ == "__main__":
    print("Feature extractor module loaded!")

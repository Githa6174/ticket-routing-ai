"""
Configuration file untuk Intelligent Ticket Routing System
"""

import os
from pathlib import Path

# ============================================================
# PROJECT STRUCTURE
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Create directories
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATA PATHS
# ============================================================
DATASET_PATH = RAW_DATA_DIR / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_data.pkl"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_data.pkl"
VAL_DATA_PATH = PROCESSED_DATA_DIR / "val_data.pkl"

# ============================================================
# MODEL PATHS
# ============================================================
PRIORITY_MODEL_PATH = MODELS_DIR / "priority_model.pkl"
QUEUE_MODEL_PATH = MODELS_DIR / "queue_model.pkl"
TYPE_MODEL_PATH = MODELS_DIR / "type_model.pkl"
TAG_MODEL_PATH = MODELS_DIR / "tag_model.pkl"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
MULTI_LABEL_BINARIZER_PATH = MODELS_DIR / "mlb.pkl"

# ============================================================
# PREPROCESSING CONFIG
# ============================================================
TEST_SIZE = 0.15
VAL_SIZE = 0.10
RANDOM_STATE = 42

SUPPORTED_LANGUAGES = ['en', 'de', 'id']
LANGUAGE_STOPWORDS = {
    'en': 'english',
    'de': 'german',
    'id': 'indonesian'
}

TEXT_CONFIG = {
    'min_length': 10,
    'max_length': 2000,
    'remove_html': True,
    'remove_urls': True,
    'remove_emails': True,
    'remove_special_chars': True,
    'remove_stopwords': True,
    'lowercase': True
}

# ============================================================
# FEATURE EXTRACTION
# ============================================================
TFIDF_CONFIG = {
    'max_features': 150,
    'min_df': 3,
    'max_df': 0.9,
    'ngram_range': (1, 2),
    'sublinear_tf': True,
    'use_idf': True
}

# ============================================================
# TARGET CLASSES
# ============================================================
PRIORITY_CLASSES = ['low', 'medium', 'high']

QUEUE_CLASSES = [
    'Technical Support',
    'Product Support',
    'Customer Service',
    'IT Support',
    'Billing and Payments',
    'Sales Support',
    'HR Support',
    'Operations',
    'Network',
    'Other'
]

TYPE_CLASSES = ['Incident', 'Request', 'Problem', 'Change']

# SLA Mapping
SLA_MAPPING = {
    'low': '1 day',
    'medium': '4 hours',
    'high': '2 hours'
}

# ============================================================
# TRAINING CONFIG
# ============================================================
TRAINING_CONFIG = {
    'cv_folds': 5,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbose': 1,
    'scoring': 'f1_weighted'
}

# ============================================================
# LOGGING
# ============================================================
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': LOGS_DIR / 'app.log'
}

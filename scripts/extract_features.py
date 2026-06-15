"""
Run feature extraction with combined features
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pickle
import logging
import numpy as np
from config import *
from feature_extractor import extract_features

logging.basicConfig(level='INFO', format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("\n" + "="*70)
    logger.info("FEATURE EXTRACTION (Embeddings + Metadata)")
    logger.info("="*70)
    
    # Load preprocessed data
    logger.info("\n📂 Loading preprocessed data...")
    with open(TRAIN_DATA_PATH, 'rb') as f:
        train_df = pickle.load(f)
    with open(VAL_DATA_PATH, 'rb') as f:
        val_df = pickle.load(f)
    with open(TEST_DATA_PATH, 'rb') as f:
        test_df = pickle.load(f)
    
    logger.info(f"✅ Loaded {len(train_df):,} train, {len(val_df):,} val, {len(test_df):,} test")
    
    # Extract features (embeddings + metadata)
    X_train, X_test, X_val, vectorizer = extract_features(
        train_texts=train_df['cleaned_text'],
        test_texts=test_df['cleaned_text'],
        val_texts=val_df['cleaned_text'],
        train_df=train_df,
        test_df=test_df,
        val_df=val_df
    )
    
    # Save features
    logger.info("\n💾 Saving features...")
    np.save(PROCESSED_DATA_DIR / 'X_train.npy', X_train)
    np.save(PROCESSED_DATA_DIR / 'X_val.npy', X_val)
    np.save(PROCESSED_DATA_DIR / 'X_test.npy', X_test)
    
    logger.info(f"✅ Features saved! Final dimensions: {X_train.shape[1]}")
    
    return X_train, X_test, X_val, train_df, val_df, test_df

if __name__ == "__main__":
    main()

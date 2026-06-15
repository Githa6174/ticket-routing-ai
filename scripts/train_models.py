"""
Run model training - Maximum Accuracy Pipeline
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pickle
import logging
import numpy as np

from config import *
from train import train_all_models, ModelTrainer

logging.basicConfig(level='INFO', format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("\n" + "="*70)
    logger.info("MODEL TRAINING PIPELINE (LightGBM - Max Accuracy)")
    logger.info("="*70)
    
    # Load data
    logger.info("\n📂 Loading data...")
    with open(TRAIN_DATA_PATH, 'rb') as f:
        train_df = pickle.load(f)
    with open(VAL_DATA_PATH, 'rb') as f:
        val_df = pickle.load(f)
    with open(TEST_DATA_PATH, 'rb') as f:
        test_df = pickle.load(f)
    
    # Load features (embeddings + metadata)
    logger.info("📊 Loading features...")
    X_train = np.load(PROCESSED_DATA_DIR / 'X_train.npy', allow_pickle=True)
    X_val = np.load(PROCESSED_DATA_DIR / 'X_val.npy', allow_pickle=True)
    X_test = np.load(PROCESSED_DATA_DIR / 'X_test.npy', allow_pickle=True)
    
    logger.info(f"   X_train: {X_train.shape}")
    logger.info(f"   X_val: {X_val.shape}")
    logger.info(f"   X_test: {X_test.shape}")
    
    # Prepare labels
    logger.info("🏷️ Preparing labels...")
    y_train_priority = train_df['priority_encoded'].values
    y_train_queue = train_df['queue_encoded'].values
    y_train_type = train_df['type_encoded'].values
    y_train_tags = np.vstack(train_df['tags_encoded'].values)
    
    y_val_priority = val_df['priority_encoded'].values
    y_val_queue = val_df['queue_encoded'].values
    y_val_type = val_df['type_encoded'].values
    
    # Train models
    models = train_all_models(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train_priority=y_train_priority,
        y_train_queue=y_train_queue,
        y_train_type=y_train_type,
        y_train_tags=y_train_tags,
        y_val_priority=y_val_priority,
        y_val_queue=y_val_queue,
        y_val_type=y_val_type,
        use_tuning=True
    )
    
    # Save models
    logger.info("\n💾 Saving models...")
    models['priority'].save(PRIORITY_MODEL_PATH)
    models['queue'].save(QUEUE_MODEL_PATH)
    models['type'].save(TYPE_MODEL_PATH)
    models['tags'].save(TAG_MODEL_PATH)
    
    logger.info(f"\n✅ ALL MODELS TRAINED & SAVED!")
    
    return models, train_df, val_df, test_df

if __name__ == "__main__":
    main()

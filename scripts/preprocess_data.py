"""
Run preprocessing pipeline
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pickle
import logging
from config import *
from preprocess import preprocess_kaggle_dataset, split_data

logging.basicConfig(
    level='INFO',
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main preprocessing"""
    
    # Step 1: Load & preprocess
    logger.info("\n" + "="*70)
    logger.info("PREPROCESSING PIPELINE")
    logger.info("="*70)
    
    df, text_cleaner, label_proc = preprocess_kaggle_dataset(str(DATASET_PATH))
    
    # Step 2: Split
    train_df, val_df, test_df = split_data(df)
    
    # Step 3: Save
    logger.info("\n💾 Saving processed data...")
    
    with open(TRAIN_DATA_PATH, 'wb') as f:
        pickle.dump(train_df, f)
    logger.info(f"✅ Train saved: {TRAIN_DATA_PATH}")
    
    with open(VAL_DATA_PATH, 'wb') as f:
        pickle.dump(val_df, f)
    logger.info(f"✅ Val saved: {VAL_DATA_PATH}")
    
    with open(TEST_DATA_PATH, 'wb') as f:
        pickle.dump(test_df, f)
    logger.info(f"✅ Test saved: {TEST_DATA_PATH}")
    
    # Save label processor
    label_proc.save(LABEL_ENCODER_PATH)
    
    logger.info(f"\n✅ PREPROCESSING COMPLETE!")
    
    return train_df, val_df, test_df, label_proc

if __name__ == "__main__":
    main()

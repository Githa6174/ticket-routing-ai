"""
Data Preprocessing Module - Multilingual Support
"""

import pandas as pd
import numpy as np
import re
import logging
import pickle
from typing import Tuple, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

try:
    from langdetect import detect, LangDetectException
except:
    print("Install: pip install langdetect")

try:
    from nltk.corpus import stopwords
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    print("Install: pip install nltk")

from config import *

# Logging setup
logging.basicConfig(
    level=LOGGING_CONFIG['level'],
    format=LOGGING_CONFIG['format']
)
logger = logging.getLogger(__name__)

# ============================================================
# MULTILINGUAL TEXT CLEANER
# ============================================================
class MultilingualTextCleaner:
    """Clean text dengan multilingual support"""
    
    def __init__(self):
        self.stop_words_cache = {}
        self._load_stopwords()
    
    def _load_stopwords(self):
        """Load stopwords untuk EN & DE"""
        for lang_code, lang_name in LANGUAGE_STOPWORDS.items():
            try:
                from nltk.corpus import stopwords as sw
                self.stop_words_cache[lang_code] = set(sw.words(lang_name))
                logger.info(f"✅ Loaded stopwords for {lang_code}")
            except Exception as e:
                logger.warning(f"⚠️ Could not load stopwords for {lang_code}")
                self.stop_words_cache[lang_code] = set()
    
    @staticmethod
    def detect_language(text: str) -> str:
        """Detect language (en atau de)"""
        if not isinstance(text, str) or len(text.strip()) < 10:
            return 'en'
        try:
            detected = detect(text)
            return 'de' if detected.startswith('de') else 'en'
        except:
            return 'en'
    
    def clean_text(self, text: str, language: Optional[str] = None) -> str:
        """Clean text dengan language-aware preprocessing"""
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Detect language
        if language is None:
            language = self.detect_language(text)
        
        # Remove HTML
        if TEXT_CONFIG['remove_html']:
            text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        if TEXT_CONFIG['remove_urls']:
            text = re.sub(r'http[s]?://\S+|www\S+', '', text)
        
        # Remove emails
        if TEXT_CONFIG['remove_emails']:
            text = re.sub(r'\S+@\S+\.\S+', '', text)
        
        # Lowercase
        if TEXT_CONFIG['lowercase']:
            text = text.lower()
        
        # Remove special chars
        if TEXT_CONFIG['remove_special_chars']:
            text = re.sub(r'[^a-z0-9\s\-\']', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords
        if TEXT_CONFIG['remove_stopwords'] and language in self.stop_words_cache:
            words = text.split()
            filtered = [w for w in words 
                       if w not in self.stop_words_cache[language] and len(w) > 2]
            text = ' '.join(filtered)
        
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess entire DataFrame"""
        df = df.copy()
        
        logger.info("="*70)
        logger.info("🔄 DATA PREPROCESSING")
        logger.info("="*70)
        
        # Handle missing values
        logger.info(f"\n📝 Initial stats:")
        logger.info(f"   Records: {len(df):,}")
        logger.info(f"   Missing subject: {df['subject'].isna().sum():,}")
        logger.info(f"   Missing body: {df['body'].isna().sum():,}")
        
        df['subject'] = df['subject'].fillna('')
        df['body'] = df['body'].fillna('')
        
        # Detect language
        if 'language' not in df.columns:
            logger.info(f"\n🌍 Detecting languages...")
            df['language'] = df['body'].apply(self.detect_language)
        else:
            df['language'] = df['language'].fillna('en').str.lower()
            df['language'] = df['language'].apply(
                lambda x: 'de' if x.startswith('de') else 'en'
            )
        
        # Combine text
        logger.info(f"\n📝 Combining subject + body...")
        df['combined_text'] = (df['subject'] + ' ' + df['body']).str.strip()
        
        # Clean text
        logger.info(f"\n🧹 Cleaning text...")
        df['cleaned_text'] = df.apply(
            lambda row: self.clean_text(row['combined_text'], row['language']),
            axis=1
        )
        
        # Remove short text
        before = len(df)
        df = df[df['cleaned_text'].str.len() >= TEXT_CONFIG['min_length']].copy()
        after = len(df)
        logger.info(f"   Removed {before - after:,} rows with insufficient text")
        
        logger.info(f"\n✅ PREPROCESSING COMPLETE: {len(df):,} records")
        
        return df

# ============================================================
# LABEL ENCODER
# ============================================================
class LabelPreprocessor:
    """Handle categorical encoding"""
    
    def __init__(self):
        self.encoders = {}
        self.classes_map = {}
    
    def fit_encode(self, labels: pd.Series, label_name: str) -> Tuple[np.ndarray, dict]:
        """Fit dan encode labels"""
        unique_labels = sorted(labels.unique())
        
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        idx_to_label = {idx: label for label, idx in label_to_idx.items()}
        
        encoded = labels.map(label_to_idx).values
        
        self.encoders[label_name] = label_to_idx
        self.classes_map[label_name] = idx_to_label
        
        logger.info(f"✅ Encoded '{label_name}': {unique_labels}")
        
        return encoded, label_to_idx
    
    def encode(self, labels: pd.Series, label_name: str) -> np.ndarray:
        """Encode menggunakan fitted encoder"""
        return labels.map(self.encoders[label_name]).values
    
    def decode(self, encoded_labels: np.ndarray, label_name: str) -> list:
        """Decode ke original values"""
        return [self.classes_map[label_name][int(idx)] for idx in encoded_labels]
    
    def get_classes(self, label_name: str) -> list:
        """Get list of classes"""
        return list(self.classes_map[label_name].values())
    
    def save(self, path: Path):
        """Save encoder"""
        with open(path, 'wb') as f:
            pickle.dump({'encoders': self.encoders, 'classes_map': self.classes_map}, f)
        logger.info(f"✅ Encoder saved to {path}")
    
    def load(self, path: Path):
        """Load encoder"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.encoders = data['encoders']
        self.classes_map = data['classes_map']
        logger.info(f"✅ Encoder loaded from {path}")

# ============================================================
# MAIN FUNCTION
# ============================================================
def preprocess_kaggle_dataset(csv_path: str) -> Tuple[pd.DataFrame, MultilingualTextCleaner, LabelPreprocessor]:
    """Preprocess Kaggle dataset lengkap"""
    
    logger.info(f"\n📂 Loading: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"✅ Loaded {len(df):,} records")
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise
    
    # Create cleaner
    text_cleaner = MultilingualTextCleaner()
    
    # Preprocess
    df = text_cleaner.preprocess_dataframe(df)
    
    # Encode labels
    label_proc = LabelPreprocessor()
    
    logger.info(f"\n🏷️ Encoding labels...")
    df['priority_encoded'], _ = label_proc.fit_encode(df['priority'], 'priority')
    df['queue_encoded'], _ = label_proc.fit_encode(df['queue'], 'queue')
    df['type_encoded'], _ = label_proc.fit_encode(df['type'], 'type')
    
    logger.info(f"\n🏷️ Extracting tags...")
    tag_cols = [f'tag_{i}' for i in range(1, 9)]
    df['tags'] = df[tag_cols].apply(lambda row: [str(x).strip() for x in row if pd.notna(x) and str(x).strip()], axis=1)
    
    all_tags = [tag for tags in df['tags'] for tag in tags]
    top_tags = [tag for tag, count in Counter(all_tags).most_common(50)]
    df['tags'] = df['tags'].apply(lambda tags: [t for t in tags if t in top_tags])
    
    mlb = MultiLabelBinarizer(classes=top_tags)
    tags_encoded = mlb.fit_transform(df['tags'])
    df['tags_encoded'] = list(tags_encoded)
    
    with open(MULTI_LABEL_BINARIZER_PATH, 'wb') as f:
        pickle.dump(mlb, f)
    logger.info(f"✅ Extracted and binarized top 50 tags")
    
    logger.info(f"\n✅ PREPROCESSING COMPLETE!")
    
    return df, text_cleaner, label_proc

# ============================================================
# TRAIN-TEST SPLIT
# ============================================================
def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data dengan stratification"""
    
    logger.info(f"\n📊 Splitting data...")
    
    # Test split
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df['priority'],
        random_state=random_state
    )
    
    # Val split
    actual_val_size = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=actual_val_size,
        stratify=train_val['priority'],
        random_state=random_state
    )
    
    logger.info(f"✅ Split complete:")
    logger.info(f"   Train: {len(train):,} ({len(train)/len(df)*100:.1f}%)")
    logger.info(f"   Val:   {len(val):,} ({len(val)/len(df)*100:.1f}%)")
    logger.info(f"   Test:  {len(test):,} ({len(test)/len(df)*100:.1f}%)")
    
    return train, val, test

# ============================================================
# SCRIPT TESTING
# ============================================================
if __name__ == "__main__":
    # Test
    test_texts = [
        "Das ist ein Test auf Deutsch",
        "This is a test in English",
        "Ich kann nicht auf das System zugreifen"
    ]
    
    cleaner = MultilingualTextCleaner()
    
    print("\n=== Language Detection Test ===")
    for text in test_texts:
        lang = cleaner.detect_language(text)
        cleaned = cleaner.clean_text(text, lang)
        print(f"Original: {text[:50]}...")
        print(f"Language: {lang}")
        print(f"Cleaned:  {cleaned}\n")

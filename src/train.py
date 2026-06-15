"""
Model Training - LightGBM + XGBoost (Maximum Accuracy)
"""

import pandas as pd
import numpy as np
import pickle
import logging
import time
from typing import Tuple, Dict, Any, Optional
from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score
import lightgbm as lgb
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

from config import *

logging.basicConfig(
    level=LOGGING_CONFIG['level'],
    format=LOGGING_CONFIG['format']
)
logger = logging.getLogger(__name__)

# ============================================================
# MODEL TRAINER
# ============================================================
class ModelTrainer:
    """Train ML models with LightGBM/XGBoost"""
    
    def __init__(self, model_type: str = 'lightgbm', random_state: int = 42):
        """Initialize trainer"""
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.best_params = None
        self.best_score = None
        self.training_time = None
    
    def _get_base_model(self, n_classes=2):
        """Get base model"""
        
        if self.model_type == 'lightgbm':
            return lgb.LGBMClassifier(
                n_estimators=500,
                max_depth=8,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1,
                class_weight='balanced'
            )
        
        elif self.model_type == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=500,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0,
                eval_metric='mlogloss'
            )
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train_with_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """Train with GridSearchCV"""
        
        n_classes = len(np.unique(y_train))
        
        logger.info(f"\n{'='*70}")
        logger.info(f"🤖 TRAINING {self.model_type.upper()}")
        logger.info(f"{'='*70}")
        logger.info(f"   Training samples: {X_train.shape[0]:,}")
        logger.info(f"   Classes: {n_classes}")
        logger.info(f"   Feature dimension: {X_train.shape[1]}")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)
        
        base_model = self._get_base_model(n_classes)
        
        # Hyperparameter grid
        if self.model_type == 'lightgbm':
            param_grid = {
                'n_estimators': [500, 800],
                'max_depth': [6, 8, 12],
                'learning_rate': [0.03, 0.05],
                'num_leaves': [31, 63],
            }
        else:  # xgboost
            param_grid = {
                'n_estimators': [500, 800],
                'max_depth': [6, 8, 12],
                'learning_rate': [0.03, 0.05],
            }
        
        logger.info(f"\n🔍 GridSearchCV ({cv_folds}-fold)...")
        
        start_time = time.time()
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=0,
            refit=True
        )
        
        grid_search.fit(X_scaled, y_train)
        
        self.training_time = time.time() - start_time
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        logger.info(f"\n✅ Training complete!")
        logger.info(f"   Best CV F1: {self.best_score:.4f}")
        logger.info(f"   Best params: {self.best_params}")
        logger.info(f"   Training time: {self.training_time:.2f}s")
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_f1 = f1_score(y_val, val_pred, average='weighted')
            val_acc = accuracy_score(y_val, val_pred)
            logger.info(f"   Val F1: {val_f1:.4f}, Val Accuracy: {val_acc:.4f}")
        
        return {
            'model': self.model,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'training_time': self.training_time
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained!")
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probabilities"""
        if self.model is None:
            raise ValueError("Model not trained!")
        if self.scaler is not None:
            X = self.scaler.transform(X)
        if not hasattr(self.model, 'predict_proba'):
            return None
        return self.model.predict_proba(X)
    
    def save(self, path: Path):
        """Save model"""
        if self.model is None:
            raise ValueError("No trained model!")
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'best_params': self.best_params,
                'best_score': self.best_score,
                'training_time': self.training_time
            }, f)
        logger.info(f"✅ Model saved to {path}")
    
    def load(self, path: Path):
        """Load model"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.scaler = data.get('scaler')
        self.model_type = data['model_type']
        self.best_params = data.get('best_params')
        self.best_score = data.get('best_score')
        self.training_time = data.get('training_time')
        logger.info(f"✅ Model loaded from {path}")

# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================
def train_all_models(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train_priority: np.ndarray,
    y_train_queue: np.ndarray,
    y_train_type: np.ndarray,
    y_train_tags: np.ndarray,
    y_val_priority: np.ndarray = None,
    y_val_queue: np.ndarray = None,
    y_val_type: np.ndarray = None,
    use_tuning: bool = True
) -> Dict[str, Any]:
    """Train all 4 models with LightGBM"""
    
    logger.info("\n" + "="*70)
    logger.info("🚀 TRAINING ALL MODELS (LightGBM)")
    logger.info("="*70)
    
    models = {}
    
    # Priority
    logger.info("\n" + "-"*70)
    logger.info("1️⃣ PRIORITY PREDICTION")
    logger.info("-"*70)
    trainer_priority = ModelTrainer(model_type='lightgbm')
    trainer_priority.train_with_tuning(X_train, y_train_priority, X_val, y_val_priority)
    models['priority'] = trainer_priority
    
    # Queue
    logger.info("\n" + "-"*70)
    logger.info("2️⃣ QUEUE/ROUTING PREDICTION")
    logger.info("-"*70)
    trainer_queue = ModelTrainer(model_type='lightgbm')
    trainer_queue.train_with_tuning(X_train, y_train_queue, X_val, y_val_queue)
    models['queue'] = trainer_queue
    
    # Type
    logger.info("\n" + "-"*70)
    logger.info("3️⃣ TICKET TYPE PREDICTION")
    logger.info("-"*70)
    trainer_type = ModelTrainer(model_type='lightgbm')
    trainer_type.train_with_tuning(X_train, y_train_type, X_val, y_val_type)
    models['type'] = trainer_type
    
    # Tags - OneVsRest with LightGBM
    logger.info("\n" + "-"*70)
    logger.info("4️⃣ TICKET TAGS PREDICTION")
    logger.info("-"*70)
    trainer_tags = ModelTrainer(model_type='lightgbm')
    trainer_tags.scaler = StandardScaler()
    X_scaled = trainer_tags.scaler.fit_transform(X_train)
    
    ovr = OneVsRestClassifier(
        lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            num_leaves=31, random_state=42, n_jobs=-1, verbose=-1
        ),
        n_jobs=-1
    )
    start_time = time.time()
    ovr.fit(X_scaled, y_train_tags)
    trainer_tags.model = ovr
    trainer_tags.training_time = time.time() - start_time
    logger.info(f"   ✅ Tags model trained in {trainer_tags.training_time:.2f}s")
    models['tags'] = trainer_tags
    
    # ============================================================
    # FINAL EVALUATION ON TEST SET
    # ============================================================
    logger.info("\n" + "="*70)
    logger.info("📊 FINAL EVALUATION ON TEST SET")
    logger.info("="*70)
    
    test_df = pickle.load(open(TEST_DATA_PATH, 'rb'))
    
    for task_name, y_col in [('priority', 'priority_encoded'), 
                              ('queue', 'queue_encoded'), 
                              ('type', 'type_encoded')]:
        y_test = test_df[y_col].values
        y_pred = models[task_name].predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        logger.info(f"\n   {task_name.upper()}:")
        logger.info(f"      Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
        logger.info(f"      Test F1-score: {f1:.4f} ({f1*100:.1f}%)")
    
    logger.info("\n" + "="*70)
    logger.info("✅ ALL MODELS TRAINED!")
    logger.info("="*70)
    
    return models

if __name__ == "__main__":
    print("Training module loaded!")

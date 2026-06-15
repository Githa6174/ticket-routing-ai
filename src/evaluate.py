"""
Model Evaluation
"""

import pandas as pd
import numpy as np
import logging
import json
from typing import Dict, Any
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from config import REPORTS_DIR, LOGGING_CONFIG

logging.basicConfig(level=LOGGING_CONFIG['level'], format=LOGGING_CONFIG['format'])
logger = logging.getLogger(__name__)

# ============================================================
# EVALUATOR
# ============================================================
class ModelEvaluator:
    """Evaluate models"""
    
    def __init__(self, task_name: str, classes: list):
        """Initialize"""
        self.task_name = task_name
        self.classes = classes
        self.metrics = {}
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        split: str = 'test'
    ) -> Dict[str, Any]:
        """Evaluate"""
        
        logger.info(f"\n{'='*70}")
        logger.info(f"📊 {self.task_name.upper()} - {split.upper()}")
        logger.info(f"{'='*70}")
        
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        logger.info(f"   Accuracy:  {results['accuracy']:.4f}")
        logger.info(f"   Precision: {results['precision_weighted']:.4f}")
        logger.info(f"   Recall:    {results['recall_weighted']:.4f}")
        logger.info(f"   F1 Score:  {results['f1_weighted']:.4f}")
        
        self.metrics[split] = results
        
        return results

# ============================================================
# MAIN
# ============================================================
def evaluate_all_models(
    models: Dict,
    label_processor,
    X_test,
    y_test_priority: np.ndarray,
    y_test_queue: np.ndarray,
    y_test_type: np.ndarray
) -> Dict:
    """Evaluate semua models"""
    
    logger.info("\n" + "="*70)
    logger.info("🔍 MODEL EVALUATION")
    logger.info("="*70)
    
    all_results = {}
    
    # Priority
    priority_classes = label_processor.get_classes('priority')
    evaluator_priority = ModelEvaluator('priority', priority_classes)
    
    y_test_pred = models['priority'].predict(X_test)
    evaluator_priority.evaluate(y_test_priority, y_test_pred, split='test')
    
    all_results['priority'] = evaluator_priority
    
    # Queue
    queue_classes = label_processor.get_classes('queue')
    evaluator_queue = ModelEvaluator('queue', queue_classes)
    
    y_test_pred = models['queue'].predict(X_test)
    evaluator_queue.evaluate(y_test_queue, y_test_pred, split='test')
    
    all_results['queue'] = evaluator_queue
    
    # Type
    type_classes = label_processor.get_classes('type')
    evaluator_type = ModelEvaluator('type', type_classes)
    
    y_test_pred = models['type'].predict(X_test)
    evaluator_type.evaluate(y_test_type, y_test_pred, split='test')
    
    all_results['type'] = evaluator_type
    
    logger.info("\n" + "="*70)
    logger.info("✅ EVALUATION COMPLETE")
    logger.info("="*70)
    
    return all_results

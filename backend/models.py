"""
Machine Learning models module
Handles model training and evaluation
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Any
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, mean_squared_error, r2_score,
    mean_absolute_error
)
from sklearn.preprocessing import LabelEncoder
import joblib
from utils.config import RANDOM_STATE, TEST_SIZE
from utils.helpers import prepare_data_for_ml, get_numeric_columns


def detect_task_type(y: pd.Series) -> str:
    """
    Detect if task is classification or regression
    
    Args:
        y: Target variable
        
    Returns:
        'classification' or 'regression'
    """
    # Check if target is numeric
    if pd.api.types.is_numeric_dtype(y):
        # If unique values are few relative to total, might be classification
        unique_ratio = y.nunique() / len(y)
        if unique_ratio < 0.1 and y.nunique() <= 20:
            return 'classification'
        return 'regression'
    else:
        return 'classification'


def train_logistic_regression(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    Train Logistic Regression model
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Dictionary with model and metrics
    """
    # Encode target if needed
    le = LabelEncoder()
    if not pd.api.types.is_numeric_dtype(y):
        y_encoded = le.fit_transform(y)
    else:
        y_encoded = y.values
        le = None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded if len(np.unique(y_encoded)) < 20 else None
    )
    
    # Train model
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if len(np.unique(y_encoded)) == 2 else None
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    results = {
        'model': model,
        'label_encoder': le,
        'accuracy': accuracy,
        'predictions': y_pred,
        'y_test': y_test,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    # ROC-AUC for binary classification
    if y_pred_proba is not None and len(np.unique(y_encoded)) == 2:
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            results['roc_auc'] = roc_auc
            results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
        except:
            pass
    
    return results


def train_random_forest(X: pd.DataFrame, y: pd.Series, task_type: str = 'auto') -> Dict[str, Any]:
    """
    Train Random Forest model
    
    Args:
        X: Features
        y: Target variable
        task_type: 'classification', 'regression', or 'auto'
        
    Returns:
        Dictionary with model and metrics
    """
    # Detect task type
    if task_type == 'auto':
        task_type = detect_task_type(y)
    
    # Encode target if needed
    le = LabelEncoder()
    if task_type == 'classification' and not pd.api.types.is_numeric_dtype(y):
        y_encoded = le.fit_transform(y)
    else:
        y_encoded = y.values
        le = None
    
    # Split data
    stratify = y_encoded if task_type == 'classification' and len(np.unique(y_encoded)) < 20 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
    )
    
    # Train model
    if task_type == 'classification':
        model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, max_depth=10)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, max_depth=10)
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    results = {
        'model': model,
        'label_encoder': le,
        'task_type': task_type,
        'predictions': y_pred,
        'y_test': y_test,
        'feature_importance': dict(zip(X.columns, model.feature_importances_))
    }
    
    if task_type == 'classification':
        y_pred_proba = model.predict_proba(X_test)[:, 1] if len(np.unique(y_encoded)) == 2 else None
        results['accuracy'] = accuracy_score(y_test, y_pred)
        results['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
        results['classification_report'] = classification_report(y_test, y_pred, output_dict=True)
        results['y_pred_proba'] = y_pred_proba
        
        # ROC-AUC for binary classification
        if y_pred_proba is not None and len(np.unique(y_encoded)) == 2:
            try:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                results['roc_auc'] = roc_auc
                results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
            except:
                pass
    else:
        results['mse'] = mean_squared_error(y_test, y_pred)
        results['rmse'] = np.sqrt(mean_squared_error(y_test, y_pred))
        results['mae'] = mean_absolute_error(y_test, y_pred)
        results['r2'] = r2_score(y_test, y_pred)
    
    return results


def train_gradient_boosting(X: pd.DataFrame, y: pd.Series, task_type: str = 'auto') -> Dict[str, Any]:
    """
    Train Gradient Boosting model
    
    Args:
        X: Features
        y: Target variable
        task_type: 'classification', 'regression', or 'auto'
        
    Returns:
        Dictionary with model and metrics
    """
    # Detect task type
    if task_type == 'auto':
        task_type = detect_task_type(y)
    
    # Encode target if needed
    le = LabelEncoder()
    if task_type == 'classification' and not pd.api.types.is_numeric_dtype(y):
        y_encoded = le.fit_transform(y)
    else:
        y_encoded = y.values
        le = None
    
    # Split data
    stratify = y_encoded if task_type == 'classification' and len(np.unique(y_encoded)) < 20 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
    )
    
    # Train model
    if task_type == 'classification':
        model = GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE, max_depth=5, learning_rate=0.1)
    else:
        model = GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE, max_depth=5, learning_rate=0.1)
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    results = {
        'model': model,
        'label_encoder': le,
        'task_type': task_type,
        'predictions': y_pred,
        'y_test': y_test,
        'feature_importance': dict(zip(X.columns, model.feature_importances_))
    }
    
    if task_type == 'classification':
        y_pred_proba = model.predict_proba(X_test)[:, 1] if len(np.unique(y_encoded)) == 2 else None
        results['accuracy'] = accuracy_score(y_test, y_pred)
        results['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
        results['classification_report'] = classification_report(y_test, y_pred, output_dict=True)
        results['y_pred_proba'] = y_pred_proba
        
        # ROC-AUC for binary classification
        if y_pred_proba is not None and len(np.unique(y_encoded)) == 2:
            try:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                results['roc_auc'] = roc_auc
                results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
            except:
                pass
    else:
        results['mse'] = mean_squared_error(y_test, y_pred)
        results['rmse'] = np.sqrt(mean_squared_error(y_test, y_pred))
        results['mae'] = mean_absolute_error(y_test, y_pred)
        results['r2'] = r2_score(y_test, y_pred)
    
    return results


def auto_train_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, Dict[str, Any]]:
    """
    Automatically train and compare multiple models (AutoML)
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Dictionary with results from all models, including best model selection
    """
    results = {}
    
    # Train Logistic Regression
    try:
        results['logistic_regression'] = train_logistic_regression(X, y)
    except Exception as e:
        results['logistic_regression'] = {'error': str(e)}
    
    # Train Random Forest
    try:
        results['random_forest'] = train_random_forest(X, y)
    except Exception as e:
        results['random_forest'] = {'error': str(e)}
    
    # Train Gradient Boosting
    try:
        results['gradient_boosting'] = train_gradient_boosting(X, y)
    except Exception as e:
        results['gradient_boosting'] = {'error': str(e)}
    
    # Auto-select best model based on ROC-AUC (for classification) or R² (for regression)
    task_type = detect_task_type(y)
    best_model = None
    best_score = -float('inf')
    
    for model_name, model_results in results.items():
        if 'error' in model_results:
            continue
        
        if task_type == 'classification':
            score = model_results.get('roc_auc', model_results.get('accuracy', 0))
        else:
            score = model_results.get('r2', -float('inf'))
        
        if score > best_score:
            best_score = score
            best_model = model_name
    
    if best_model:
        results['best_model'] = best_model
        results['best_score'] = best_score
    
    return results


def explain_prediction(model, X: pd.DataFrame, feature_names: List[str], top_n: int = 5) -> Dict[str, Any]:
    """
    Explain model prediction using feature importance (XAI)
    
    Args:
        model: Trained model with feature_importances_ attribute
        X: Feature DataFrame
        feature_names: List of feature names
        top_n: Number of top features to return
        
    Returns:
        Dictionary with explanation including top contributing features
    """
    if not hasattr(model, 'feature_importances_'):
        return {'error': 'Model does not support feature importance'}
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Create feature importance dictionary
    feature_importance_dict = dict(zip(feature_names, importances))
    
    # Sort by importance
    sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Get top N features
    top_features = sorted_features[:top_n]
    
    # Calculate percentage contribution
    total_importance = sum(importances)
    top_features_with_pct = [
        {
            'feature': feat,
            'importance': imp,
            'contribution_pct': (imp / total_importance * 100) if total_importance > 0 else 0
        }
        for feat, imp in top_features
    ]
    
    # Generate text summary
    summary_parts = [f"Top {top_n} Contributing Features:\n"]
    for i, feat_info in enumerate(top_features_with_pct, 1):
        summary_parts.append(
            f"{i}. {feat_info['feature']}: {feat_info['contribution_pct']:.1f}% "
            f"(importance: {feat_info['importance']:.4f})"
        )
    
    explanation = {
        'feature_importance': feature_importance_dict,
        'top_features': top_features_with_pct,
        'summary': '\n'.join(summary_parts)
    }
    
    return explanation

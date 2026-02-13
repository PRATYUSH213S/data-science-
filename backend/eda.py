"""
Exploratory Data Analysis module
Generates EDA reports and visualizations
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from utils.helpers import get_numeric_columns, get_categorical_columns


def generate_summary_statistics(df: pd.DataFrame) -> Dict[str, any]:
    """
    Generate summary statistics for the dataset
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with summary statistics
    """
    summary = {
        'shape': df.shape,
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'numeric_columns': len(get_numeric_columns(df)),
        'categorical_columns': len(get_categorical_columns(df)),
        'missing_values_total': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum()
    }
    
    return summary


def calculate_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate correlation matrix for numeric columns
    
    Args:
        df: Input DataFrame
        
    Returns:
        Correlation matrix DataFrame
    """
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    
    return df[numeric_cols].corr()


def get_column_distributions(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Get distribution statistics for numeric columns
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with distribution stats per column
    """
    distributions = {}
    numeric_cols = get_numeric_columns(df)
    
    for col in numeric_cols:
        distributions[col] = {
            'mean': df[col].mean(),
            'median': df[col].median(),
            'std': df[col].std(),
            'min': df[col].min(),
            'max': df[col].max(),
            'skewness': df[col].skew(),
            'kurtosis': df[col].kurtosis()
        }
    
    return distributions


def analyze_categorical_features(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Analyze categorical features
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with categorical analysis
    """
    analysis = {}
    categorical_cols = get_categorical_columns(df)
    
    for col in categorical_cols:
        value_counts = df[col].value_counts()
        analysis[col] = {
            'unique_values': df[col].nunique(),
            'most_frequent': value_counts.index[0] if len(value_counts) > 0 else None,
            'most_frequent_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
            'top_5_values': value_counts.head(5).to_dict()
        }
    
    return analysis


def detect_temporal_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect columns that might be temporal/date columns
    
    Args:
        df: Input DataFrame
        
    Returns:
        List of potential temporal column names
    """
    temporal_cols = []
    
    # Check for datetime dtypes
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    temporal_cols.extend(datetime_cols)
    
    # Check for string columns that might be dates
    categorical_cols = get_categorical_columns(df)
    for col in categorical_cols:
        if any(keyword in col.lower() for keyword in ['date', 'time', 'day', 'month', 'year']):
            temporal_cols.append(col)
    
    return temporal_cols


def generate_eda_report(df: pd.DataFrame) -> Dict[str, any]:
    """
    Generate comprehensive EDA report
    
    Args:
        df: Input DataFrame
        
    Returns:
        Complete EDA report dictionary
    """
    report = {
        'summary_statistics': generate_summary_statistics(df),
        'correlation_matrix': calculate_correlation_matrix(df),
        'distributions': get_column_distributions(df),
        'categorical_analysis': analyze_categorical_features(df),
        'temporal_columns': detect_temporal_columns(df),
        'column_info': {
            'numeric': get_numeric_columns(df),
            'categorical': get_categorical_columns(df),
            'all': df.columns.tolist()
        }
    }
    
    return report

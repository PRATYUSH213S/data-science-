"""
Data preprocessing module
Handles data cleaning and preparation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from utils.helpers import get_numeric_columns, get_categorical_columns


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    df_clean = df.copy()
    
    # Remove duplicate rows
    df_clean = df_clean.drop_duplicates()
    
    # Remove columns with all missing values
    df_clean = df_clean.dropna(axis=1, how='all')
    
    return df_clean


def handle_missing_values(df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
    """
    Handle missing values in the dataset
    
    Args:
        df: Input DataFrame
        strategy: 'median', 'mean', 'mode', or 'drop'
        
    Returns:
        DataFrame with handled missing values
    """
    df_clean = df.copy()
    
    numeric_cols = get_numeric_columns(df_clean)
    categorical_cols = get_categorical_columns(df_clean)
    
    if strategy == 'drop':
        df_clean = df_clean.dropna()
    elif strategy == 'median':
        for col in numeric_cols:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
        for col in categorical_cols:
            df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown', inplace=True)
    elif strategy == 'mean':
        for col in numeric_cols:
            df_clean[col].fillna(df_clean[col].mean(), inplace=True)
        for col in categorical_cols:
            df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown', inplace=True)
    elif strategy == 'mode':
        for col in df_clean.columns:
            if col in numeric_cols:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown', inplace=True)
    
    return df_clean


def get_missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate missing values report
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values statistics
    """
    missing_count = df.isnull().sum()
    missing_percent = (df.isnull().sum() / len(df)) * 100
    
    report = pd.DataFrame({
        'Column': missing_count.index,
        'Missing Count': missing_count.values,
        'Missing Percentage': missing_percent.values
    })
    
    report = report[report['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    return report


def detect_outliers(df: pd.DataFrame, method: str = 'iqr') -> Dict[str, List[int]]:
    """
    Detect outliers in numeric columns
    
    Args:
        df: Input DataFrame
        method: 'iqr' or 'zscore'
        
    Returns:
        Dictionary mapping column names to outlier indices
    """
    outliers = {}
    numeric_cols = get_numeric_columns(df)
    
    for col in numeric_cols:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_indices = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_indices = df[z_scores > 3].index.tolist()
        
        if outlier_indices:
            outliers[col] = outlier_indices
    
    return outliers

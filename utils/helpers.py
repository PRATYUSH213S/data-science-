"""
Helper utility functions
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
import json


def detect_data_types(df: pd.DataFrame) -> Dict[str, str]:
    """
    Detect and categorize column data types
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary mapping column names to data types
    """
    type_mapping = {}
    
    for col in df.columns:
        dtype = str(df[col].dtype)
        
        if dtype.startswith('int'):
            type_mapping[col] = 'numeric'
        elif dtype.startswith('float'):
            type_mapping[col] = 'numeric'
        elif dtype == 'object':
            # Check if it's actually numeric stored as string
            try:
                pd.to_numeric(df[col].dropna())
                type_mapping[col] = 'numeric'
            except:
                type_mapping[col] = 'categorical'
        elif dtype.startswith('datetime'):
            type_mapping[col] = 'datetime'
        else:
            type_mapping[col] = 'categorical'
    
    return type_mapping


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Get list of numeric column names"""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Get list of categorical column names"""
    return df.select_dtypes(include=['object']).columns.tolist()


def get_datetime_columns(df: pd.DataFrame) -> List[str]:
    """Get list of datetime column names"""
    return df.select_dtypes(include=['datetime64']).columns.tolist()


def prepare_data_for_ml(df: pd.DataFrame, target_column: str = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare data for machine learning
    
    Args:
        df: Input DataFrame
        target_column: Name of target column (if None, uses last column)
        
    Returns:
        X (features), y (target)
    """
    df_clean = df.copy()
    
    # Handle missing values
    numeric_cols = get_numeric_columns(df_clean)
    categorical_cols = get_categorical_columns(df_clean)
    
    # Fill numeric missing values with median
    for col in numeric_cols:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    # Fill categorical missing values with mode
    for col in categorical_cols:
        df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown', inplace=True)
    
    # Encode categorical variables
    for col in categorical_cols:
        if col != target_column:
            df_clean = pd.get_dummies(df_clean, columns=[col], prefix=col, drop_first=True)
    
    # Select target
    if target_column is None:
        target_column = df_clean.columns[-1]
    
    if target_column in df_clean.columns:
        y = df_clean[target_column]
        X = df_clean.drop(columns=[target_column])
    else:
        raise ValueError(f"Target column '{target_column}' not found")
    
    return X, y


def format_number(num: float, decimals: int = 2) -> str:
    """Format number for display"""
    if pd.isna(num):
        return "N/A"
    return f"{num:,.{decimals}f}"


def generate_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate comprehensive dataset summary for AI insights
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with dataset summary
    """
    summary = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "numeric_columns": get_numeric_columns(df),
        "categorical_columns": get_categorical_columns(df),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "statistics": {}
    }
    
    # Add statistics for numeric columns
    numeric_cols = get_numeric_columns(df)
    if numeric_cols:
        summary["statistics"]["numeric"] = df[numeric_cols].describe().to_dict()
    
    # Add value counts for categorical columns
    categorical_cols = get_categorical_columns(df)
    if categorical_cols:
        summary["statistics"]["categorical"] = {}
        for col in categorical_cols[:5]:  # Limit to first 5 to avoid huge output
            summary["statistics"]["categorical"][col] = df[col].value_counts().head(10).to_dict()
    
    return summary


def convert_nl_query_to_pandas(query: str, df: pd.DataFrame, column_mapping: Dict[str, str] = None) -> str:
    """
    Convert natural language query to pandas code (helper for AI)
    
    Args:
        query: Natural language query
        df: DataFrame name
        column_mapping: Optional mapping of query terms to actual column names
        
    Returns:
        Pandas code string
    """
    # This is a helper function - actual conversion will be done by LLM
    # This provides a template structure
    return f"# Query: {query}\n# DataFrame: {df}\n# Implement pandas logic here"

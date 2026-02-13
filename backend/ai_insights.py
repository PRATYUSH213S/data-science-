"""
AI Insights module using OpenAI API
Generates natural language insights and handles NL queries
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import json
import os
from utils.config import OPENAI_API_KEY, OPENAI_MODEL
from utils.helpers import generate_dataset_summary


try:
    import openai
    OPENAI_AVAILABLE = True
    if OPENAI_API_KEY:
        openai.api_key = OPENAI_API_KEY
except ImportError:
    OPENAI_AVAILABLE = False


def generate_business_insights(df: pd.DataFrame, context: str = "") -> str:
    """
    Generate AI-powered business insights from dataset
    
    Args:
        df: Input DataFrame
        context: Additional context about the business/dataset
        
    Returns:
        Natural language insights string
    """
    if not OPENAI_AVAILABLE:
        return "OpenAI library not installed. Install with: pip install openai"
    
    if not OPENAI_API_KEY:
        return "OpenAI API key not configured. Please set OPENAI_API_KEY environment variable."
    
    # Generate dataset summary
    summary = generate_dataset_summary(df)
    
    # Prepare prompt
    prompt = f"""You are a senior data analyst and business intelligence expert. Analyze the following dataset summary and provide actionable business insights.

Dataset Summary:
- Shape: {summary['shape']}
- Columns: {', '.join(summary['columns'][:10])}
- Numeric Columns: {', '.join(summary['numeric_columns'][:10]) if summary['numeric_columns'] else 'None'}
- Missing Values: {sum(summary['missing_values'].values())} total

{context}

Please provide:
1. Key findings and patterns
2. Business opportunities and risks
3. Recommendations for action
4. Data quality observations

Format your response in clear, professional business language suitable for executives."""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert data analyst providing business intelligence insights."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        
        insights = response.choices[0].message.content
        return insights
    
    except Exception as e:
        return f"Error generating insights: {str(e)}"


def convert_nl_to_pandas_query(query: str, df: pd.DataFrame, sample_rows: int = 5) -> Dict[str, Any]:
    """
    Convert natural language query to pandas code using LLM
    
    Args:
        query: Natural language query
        df: DataFrame to query
        sample_rows: Number of sample rows to include in context
        
    Returns:
        Dictionary with pandas code and explanation
    """
    if not OPENAI_AVAILABLE:
        return {
            'code': '# OpenAI not available',
            'explanation': 'OpenAI library not installed',
            'error': True
        }
    
    if not OPENAI_API_KEY:
        return {
            'code': '# API key not configured',
            'explanation': 'Please set OPENAI_API_KEY environment variable',
            'error': True
        }
    
    # Get sample data and column info
    sample_data = df.head(sample_rows).to_string()
    column_info = {
        'columns': df.columns.tolist(),
        'numeric': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical': df.select_dtypes(include=['object']).columns.tolist(),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
    }
    
    prompt = f"""Convert the following natural language query into pandas code.

DataFrame name: df
DataFrame shape: {df.shape}
Columns: {', '.join(df.columns.tolist())}
Numeric columns: {', '.join(column_info['numeric'])}
Categorical columns: {', '.join(column_info['categorical'])}

Sample data (first {sample_rows} rows):
{sample_data}

User Query: {query}

Instructions:
1. Generate valid pandas code that answers the query
2. Use only the columns available in the DataFrame
3. Return the code as a string that can be executed
4. Include comments explaining the logic
5. Handle edge cases (missing values, etc.)

Respond in JSON format:
{{
    "code": "pandas code here",
    "explanation": "brief explanation of what the code does"
}}"""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a pandas expert. Convert natural language queries to pandas code."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        result['error'] = False
        return result
    
    except Exception as e:
        return {
            'code': f'# Error: {str(e)}',
            'explanation': f'Failed to convert query: {str(e)}',
            'error': True
        }


def execute_nl_query(query: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Execute natural language query on DataFrame
    
    Args:
        query: Natural language query
        df: DataFrame to query
        
    Returns:
        Dictionary with results and metadata
    """
    # Convert NL to pandas code
    conversion_result = convert_nl_to_pandas_query(query, df)
    
    if conversion_result.get('error'):
        return {
            'success': False,
            'error': conversion_result.get('explanation', 'Unknown error'),
            'code': conversion_result.get('code', ''),
            'result': None
        }
    
    # Execute the code
    try:
        code = conversion_result['code']
        # Create safe execution environment
        safe_dict = {'df': df, 'pd': pd, 'np': np}
        exec(f"result = {code}", {"__builtins__": {}}, safe_dict)
        result = safe_dict.get('result')
        
        return {
            'success': True,
            'code': code,
            'explanation': conversion_result.get('explanation', ''),
            'result': result,
            'result_type': type(result).__name__
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'code': conversion_result.get('code', ''),
            'result': None
        }


def generate_ai_report(df: pd.DataFrame, eda_results: Dict = None, ml_results: Dict = None, 
                       clustering_results: Dict = None, forecasting_results: Dict = None) -> str:
    """
    Generate comprehensive AI-powered business report
    
    Args:
        df: Input DataFrame
        eda_results: EDA analysis results
        ml_results: ML model results
        clustering_results: Clustering results
        forecasting_results: Forecasting results
        
    Returns:
        Complete business report as string
    """
    if not OPENAI_AVAILABLE or not OPENAI_API_KEY:
        return "AI report generation requires OpenAI API key. Please configure OPENAI_API_KEY."
    
    # Prepare context
    summary = generate_dataset_summary(df)
    
    context_parts = [
        f"Dataset: {summary['shape'][0]} rows, {summary['shape'][1]} columns"
    ]
    
    if eda_results:
        context_parts.append(f"EDA: Found {len(summary['numeric_columns'])} numeric and {len(summary['categorical_columns'])} categorical features")
    
    if ml_results:
        models_trained = [k for k in ml_results.keys() if 'error' not in ml_results[k]]
        context_parts.append(f"ML Models: Trained {len(models_trained)} models")
        for model_name in models_trained:
            if 'accuracy' in ml_results[model_name]:
                context_parts.append(f"  - {model_name}: Accuracy = {ml_results[model_name]['accuracy']:.2%}")
    
    if clustering_results:
        context_parts.append(f"Clustering: Created {clustering_results.get('n_clusters', 0)} customer segments")
    
    if forecasting_results:
        context_parts.append(f"Forecasting: Generated {forecasting_results.get('periods', 0)} period forecast")
    
    context = "\n".join(context_parts)
    
    prompt = f"""Generate a comprehensive executive business intelligence report based on the following analysis:

{context}

Dataset Summary:
- Total Records: {summary['shape'][0]}
- Features: {summary['shape'][1]}
- Missing Data: {sum(summary['missing_values'].values())} total missing values

Please create a professional business report with:
1. Executive Summary
2. Key Findings
3. Data Quality Assessment
4. Business Insights
5. Recommendations
6. Next Steps

Format as a clear, actionable report suitable for business stakeholders."""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a senior business intelligence analyst creating executive reports."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        
        report = response.choices[0].message.content
        return report
    
    except Exception as e:
        return f"Error generating report: {str(e)}"

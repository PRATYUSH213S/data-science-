"""
FastAPI backend API endpoints
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import io
from typing import Dict, Any, Optional
import json

from backend.preprocessing import clean_data, handle_missing_values, get_missing_values_report
from backend.eda import generate_eda_report
from backend.models import auto_train_models
from backend.clustering import perform_kmeans_clustering
from backend.forecasting import auto_forecast
from backend.ai_insights import generate_business_insights, execute_nl_query, generate_ai_report

app = FastAPI(title="AI BI Platform API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage for current dataset (in production, use proper database)
current_dataset = None
current_df = None


@app.get("/")
def root():
    """Root endpoint"""
    return {"message": "AI BI Platform API", "status": "running"}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload CSV file
    
    Args:
        file: CSV file to upload
        
    Returns:
        Upload confirmation and dataset info
    """
    global current_dataset, current_df
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Clean data
        df = clean_data(df)
        
        current_df = df
        current_dataset = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
        }
        
        return {
            "message": "File uploaded successfully",
            "dataset": current_dataset
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.get("/dataset/info")
def get_dataset_info():
    """Get current dataset information"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    return {
        "shape": current_df.shape,
        "columns": current_df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in current_df.dtypes.items()},
        "head": current_df.head(10).to_dict(orient='records')
    }


@app.get("/eda")
def perform_eda():
    """Perform Exploratory Data Analysis"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        report = generate_eda_report(current_df)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        report_serializable = convert_to_serializable(report)
        
        return report_serializable
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"EDA error: {str(e)}")


@app.post("/ml/train")
def train_models(target_column: Optional[str] = None):
    """Train machine learning models"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        from utils.helpers import prepare_data_for_ml
        
        X, y = prepare_data_for_ml(current_df, target_column)
        results = auto_train_models(X, y)
        
        # Convert results to serializable format
        serializable_results = {}
        for model_name, model_results in results.items():
            if 'error' in model_results:
                serializable_results[model_name] = model_results
            else:
                serializable_results[model_name] = {
                    k: v for k, v in model_results.items() 
                    if k not in ['model', 'label_encoder', 'scaler']
                }
        
        return serializable_results
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ML training error: {str(e)}")


@app.post("/clustering")
def perform_clustering(n_clusters: int = 3, columns: Optional[str] = None):
    """Perform KMeans clustering"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        column_list = json.loads(columns) if columns else None
        results = perform_kmeans_clustering(current_df, n_clusters=n_clusters, columns=column_list)
        
        # Remove non-serializable objects
        serializable_results = {
            k: v for k, v in results.items() 
            if k not in ['model', 'scaler', 'df_clustered']
        }
        serializable_results['cluster_labels'] = results['cluster_labels']
        serializable_results['cluster_stats'] = results['cluster_stats']
        
        return serializable_results
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clustering error: {str(e)}")


@app.post("/forecast")
def forecast(date_column: str, value_column: str, method: str = "prophet", periods: int = 30):
    """Perform time series forecasting"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        results = auto_forecast(
            current_df, 
            date_column=date_column, 
            value_column=value_column,
            method=method,
            periods=periods
        )
        
        # Convert to serializable format
        serializable_results = {
            'forecast': results['forecast'].to_dict(orient='records'),
            'historical': results['historical'].to_dict(orient='records'),
            'periods': results['periods']
        }
        
        return serializable_results
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecasting error: {str(e)}")


@app.post("/ai/insights")
def get_ai_insights(context: Optional[str] = ""):
    """Generate AI-powered business insights"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        insights = generate_business_insights(current_df, context=context)
        return {"insights": insights}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI insights error: {str(e)}")


@app.post("/ai/query")
def execute_query(query: str):
    """Execute natural language query"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        result = execute_nl_query(query, current_df)
        
        # Convert result to serializable format
        if result['success'] and result['result'] is not None:
            if isinstance(result['result'], pd.DataFrame):
                result['result'] = result['result'].to_dict(orient='records')
            elif isinstance(result['result'], pd.Series):
                result['result'] = result['result'].to_dict()
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@app.post("/ai/report")
def generate_report():
    """Generate comprehensive AI report"""
    global current_df
    
    if current_df is None:
        raise HTTPException(status_code=404, detail="No dataset loaded")
    
    try:
        # Get all analysis results (simplified - in production, cache these)
        eda_results = generate_eda_report(current_df)
        
        report = generate_ai_report(
            current_df,
            eda_results=eda_results
        )
        
        return {"report": report}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report generation error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

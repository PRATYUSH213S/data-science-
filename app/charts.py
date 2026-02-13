"""
Chart generation utilities for Streamlit
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """
    Create correlation heatmap using Plotly with dark theme
    
    Args:
        corr_matrix: Correlation matrix DataFrame
        
    Returns:
        Plotly figure
    """
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10, "color": "#E6EDF3"},
        colorbar=dict(title="Correlation", titlefont={"color": "#E6EDF3"}, tickfont={"color": "#E6EDF3"}),
        hovertemplate='<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            "text": "Correlation Heatmap",
            "font": {"color": "#E6EDF3", "size": 20}
        },
        width=800,
        height=600,
        xaxis_title="",
        yaxis_title="",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        transition={"duration": 500}
    )
    
    return fig


def plot_distribution(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Plot distribution of a numeric column with dark theme
    
    Args:
        df: DataFrame
        column: Column name
        
    Returns:
        Plotly figure
    """
    fig = px.histogram(
        df, 
        x=column,
        nbins=30,
        title=f"Distribution of {column}",
        labels={column: column},
        color_discrete_sequence=['#00D4FF']
    )
    
    fig.update_traces(
        marker=dict(line=dict(width=1, color='#8B5CF6')),
        hovertemplate='<b>Value:</b> %{x}<br><b>Count:</b> %{y}<extra></extra>'
    )
    
    fig.update_layout(
        width=800,
        height=500,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        title={"font": {"color": "#E6EDF3", "size": 20}},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        transition={"duration": 500}
    )
    
    return fig


def plot_confusion_matrix(cm: List[List[int]], labels: List[str] = None) -> go.Figure:
    """
    Plot confusion matrix with dark theme
    
    Args:
        cm: Confusion matrix as 2D list
        labels: Class labels
        
    Returns:
        Plotly figure
    """
    if labels is None:
        labels = [f"Class {i}" for i in range(len(cm))]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 14, "color": "#E6EDF3"},
        colorbar=dict(title="Count", titlefont={"color": "#E6EDF3"}, tickfont={"color": "#E6EDF3"}),
        hovertemplate='<b>Predicted:</b> %{x}<br><b>Actual:</b> %{y}<br><b>Count:</b> %{z}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            "text": "Confusion Matrix",
            "font": {"color": "#E6EDF3", "size": 20}
        },
        width=600,
        height=500,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        transition={"duration": 500}
    )
    
    return fig


def plot_roc_curve(fpr: List[float], tpr: List[float], auc: float = None) -> go.Figure:
    """
    Plot ROC curve with dark theme and glow effect
    
    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc: AUC score
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {auc:.3f})' if auc else 'ROC Curve',
        line=dict(width=3, color='#00D4FF'),
        fill='tozeroy',
        fillcolor='rgba(0, 212, 255, 0.1)',
        hovertemplate='<b>FPR:</b> %{x:.3f}<br><b>TPR:</b> %{y:.3f}<extra></extra>'
    ))
    
    # Add diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(dash='dash', color='#8B949E', width=2)
    ))
    
    fig.update_layout(
        title={
            "text": "ROC Curve" + (f" (AUC = {auc:.3f})" if auc else ""),
            "font": {"color": "#E6EDF3", "size": 20}
        },
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=700,
        height=500,
        showlegend=True,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        legend={"font": {"color": "#E6EDF3"}},
        transition={"duration": 500}
    )
    
    return fig


def plot_clusters_2d(pca_data: List[List[float]], cluster_labels: List[int], 
                     explained_variance: List[float] = None) -> go.Figure:
    """
    Plot 2D cluster visualization with dark theme
    
    Args:
        pca_data: 2D PCA data
        cluster_labels: Cluster labels
        explained_variance: Explained variance ratio
        
    Returns:
        Plotly figure
    """
    df_plot = pd.DataFrame({
        'PC1': [point[0] for point in pca_data],
        'PC2': [point[1] for point in pca_data],
        'Cluster': cluster_labels
    })
    
    fig = px.scatter(
        df_plot,
        x='PC1',
        y='PC2',
        color='Cluster',
        title="Customer Segmentation (2D PCA Visualization)",
        labels={
            'PC1': f'PC1 ({explained_variance[0]:.1%} variance)' if explained_variance else 'PC1',
            'PC2': f'PC2 ({explained_variance[1]:.1%} variance)' if explained_variance else 'PC2'
        },
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    
    fig.update_traces(
        marker=dict(size=8, line=dict(width=1, color='white')),
        hovertemplate='<b>PC1:</b> %{x:.3f}<br><b>PC2:</b> %{y:.3f}<br><b>Cluster:</b> %{marker.color}<extra></extra>'
    )
    
    fig.update_layout(
        width=800,
        height=600,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        title={"font": {"color": "#E6EDF3", "size": 20}},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        legend={"font": {"color": "#E6EDF3"}},
        transition={"duration": 500}
    )
    
    return fig


def plot_forecast(historical: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    """
    Plot time series forecast with dark theme and confidence interval shading
    
    Args:
        historical: Historical data with 'ds' and 'y' columns
        forecast: Forecast data with 'ds', 'yhat', 'yhat_lower', 'yhat_upper'
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Historical data
    if isinstance(historical, list):
        historical = pd.DataFrame(historical)
    if isinstance(forecast, list):
        forecast = pd.DataFrame(forecast)
    
    # Confidence interval (shaded area) - plot first so it's behind
    if 'yhat_lower' in forecast.columns and 'yhat_upper' in forecast.columns:
        fig.add_trace(go.Scatter(
            x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
            y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(139, 92, 246, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Confidence Interval',
            showlegend=True,
            hovertemplate='<b>Date:</b> %{x}<br><b>Upper:</b> %{y:.2f}<extra></extra>'
        ))
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical['ds'],
        y=historical['y'],
        mode='lines',
        name='Historical',
        line=dict(color='#00D4FF', width=3),
        hovertemplate='<b>Date:</b> %{x}<br><b>Value:</b> %{y:.2f}<extra></extra>'
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast['ds'],
        y=forecast['yhat'],
        mode='lines',
        name='Forecast',
        line=dict(color='#8B5CF6', width=3, dash='dash'),
        hovertemplate='<b>Date:</b> %{x}<br><b>Forecast:</b> %{y:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            "text": "Time Series Forecast",
            "font": {"color": "#E6EDF3", "size": 20}
        },
        xaxis_title="Date",
        yaxis_title="Value",
        width=1000,
        height=500,
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        legend={"font": {"color": "#E6EDF3"}},
        transition={"duration": 500}
    )
    
    return fig


def plot_feature_importance(importance_dict: Dict[str, float], top_n: int = 10) -> go.Figure:
    """
    Plot feature importance with dark theme and gradient colors
    
    Args:
        importance_dict: Dictionary mapping feature names to importance scores
        top_n: Number of top features to show
        
    Returns:
        Plotly figure
    """
    # Sort by importance
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    features = [f[0] for f in sorted_features]
    importances = [f[1] for f in sorted_features]
    
    # Create gradient colors from purple to blue
    colors = [f"rgba({139 + int((255-139)*i/len(importances))}, {92 + int((212-92)*i/len(importances))}, {246 + int((255-246)*i/len(importances))}, 0.8)" 
              for i in range(len(importances))]
    
    fig = go.Figure(data=go.Bar(
        x=importances,
        y=features,
        orientation='h',
        marker=dict(
            color=importances,
            colorscale=[[0, '#8B5CF6'], [1, '#00D4FF']],
            showscale=True,
            colorbar=dict(title="Importance", titlefont={"color": "#E6EDF3"}, tickfont={"color": "#E6EDF3"})
        ),
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            "text": f"Top {top_n} Feature Importance (XAI)",
            "font": {"color": "#E6EDF3", "size": 20}
        },
        xaxis_title="Importance Score",
        yaxis_title="Feature",
        width=800,
        height=max(400, len(features) * 40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        transition={"duration": 500}
    )
    
    return fig


def plot_missing_values(missing_report: pd.DataFrame) -> go.Figure:
    """
    Plot missing values report with dark theme
    
    Args:
        missing_report: DataFrame with missing values statistics
        
    Returns:
        Plotly figure
    """
    fig = go.Figure(data=go.Bar(
        x=missing_report['Column'],
        y=missing_report['Missing Percentage'],
        marker=dict(
            color=missing_report['Missing Percentage'],
            colorscale=[[0, '#22C55E'], [0.5, '#F59E0B'], [1, '#EF4444']],
            showscale=True,
            colorbar=dict(title="Missing %", titlefont={"color": "#E6EDF3"}, tickfont={"color": "#E6EDF3"})
        ),
        hovertemplate='<b>%{x}</b><br>Missing: %{y:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            "text": "Missing Values by Column",
            "font": {"color": "#E6EDF3", "size": 20}
        },
        xaxis_title="Column",
        yaxis_title="Missing Percentage (%)",
        width=1000,
        height=500,
        xaxis_tickangle=-45,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font={"color": "#E6EDF3"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        transition={"duration": 500}
    )
    
    return fig

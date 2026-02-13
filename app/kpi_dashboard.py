"""
Animated KPI Dashboard Component
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, Optional


def calculate_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate KPIs from dataset
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with KPI values
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    kpis = {
        'total_revenue': 0.0,
        'growth_rate': 0.0,
        'churn_risk': 0.0,
        'ai_confidence': 0.0
    }
    
    if not numeric_cols:
        return kpis
    
    # Calculate Total Revenue (sum of first numeric column or all numeric columns)
    if len(numeric_cols) > 0:
        # Try to find revenue-like columns
        revenue_cols = [col for col in numeric_cols if any(term in col.lower() for term in ['revenue', 'sales', 'amount', 'price', 'value'])]
        if revenue_cols:
            kpis['total_revenue'] = float(df[revenue_cols[0]].sum())
        else:
            kpis['total_revenue'] = float(df[numeric_cols[0]].sum())
    
    # Calculate Growth Rate (percentage change in first numeric column)
    if len(numeric_cols) > 0:
        col = revenue_cols[0] if revenue_cols else numeric_cols[0]
        if len(df) > 1:
            first_half = df[col].iloc[:len(df)//2].mean()
            second_half = df[col].iloc[len(df)//2:].mean()
            if first_half > 0:
                kpis['growth_rate'] = ((second_half - first_half) / first_half) * 100
    
    # Calculate Churn Risk (based on missing values and negative trends)
    missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
    if len(numeric_cols) > 0:
        col = numeric_cols[0]
        if len(df) > 1:
            recent_trend = df[col].iloc[-min(10, len(df)):].mean()
            earlier_trend = df[col].iloc[:min(10, len(df))].mean()
            if earlier_trend > 0:
                trend_change = ((recent_trend - earlier_trend) / earlier_trend) * 100
                kpis['churn_risk'] = max(0, min(100, 50 - trend_change + missing_pct))
    
    # AI Confidence Score (based on data quality)
    data_quality_score = 100 - missing_pct
    if len(df) > 100:
        data_quality_score += 10
    if len(numeric_cols) >= 3:
        data_quality_score += 10
    kpis['ai_confidence'] = min(100, max(0, data_quality_score))
    
    return kpis


def render_kpi_dashboard(df: pd.DataFrame):
    """
    Render animated KPI dashboard
    
    Args:
        df: Input DataFrame
    """
    if df is None or df.empty:
        return
    
    kpis = calculate_kpis(df)
    
    # Create KPI cards with animations
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Revenue</div>
                <div class="kpi-value">${kpis['total_revenue']:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        growth_color = "#22C55E" if kpis['growth_rate'] > 0 else "#EF4444"
        growth_icon = "📈" if kpis['growth_rate'] > 0 else "📉"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Growth Rate</div>
                <div class="kpi-value" style="color: {growth_color};">{growth_icon} {kpis['growth_rate']:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col3:
        churn_color = "#EF4444" if kpis['churn_risk'] > 50 else "#22C55E"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Churn Risk</div>
                <div class="kpi-value" style="color: {churn_color};">{kpis['churn_risk']:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col4:
        confidence_color = "#22C55E" if kpis['ai_confidence'] > 70 else "#F59E0B"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">AI Confidence</div>
                <div class="kpi-value" style="color: {confidence_color};">{kpis['ai_confidence']:.0f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

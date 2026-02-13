"""
Main Streamlit application
AI Smart Business Intelligence & Forecasting Platform
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from app.ui_components import (
    render_sidebar,
    render_data_upload,
    render_eda_dashboard,
    render_ml_predictions,
    render_clustering,
    render_forecasting,
    render_ai_insights,
    render_ai_report
)
from app.styles import inject_custom_css

# Page configuration
st.set_page_config(
    page_title="AI BI Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject premium dark theme CSS
inject_custom_css()

# Initialize session state
if 'df' not in st.session_state:
    st.session_state['df'] = None
if 'file_name' not in st.session_state:
    st.session_state['file_name'] = None

def main():
    """Main application function"""
    
    # Add page container with fade-in animation
    st.markdown('<div class="page-container">', unsafe_allow_html=True)
    
    # Render sidebar and get selected page
    page = render_sidebar()
    
    # Get current dataset
    df = st.session_state.get('df')
    
    # Route to appropriate page
    if page == "📊 Upload Data":
        new_df = render_data_upload()
        if new_df is not None:
            st.session_state['df'] = new_df
    
    elif page == "🔍 EDA Dashboard":
        render_eda_dashboard(df)
    
    elif page == "🤖 ML Predictions":
        render_ml_predictions(df)
    
    elif page == "👥 Customer Segmentation":
        render_clustering(df)
    
    elif page == "📈 Forecasting":
        render_forecasting(df)
    
    elif page == "🧠 AI Insights":
        render_ai_insights(df)
    
    elif page == "📄 AI Report Generator":
        render_ai_report(df)
    
    # Close page container
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #8B949E; padding: 1rem;'>"
        "AI Smart Business Intelligence & Forecasting Platform | Built with Streamlit & OpenAI"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()

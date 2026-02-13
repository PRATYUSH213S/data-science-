"""
UI Components for Streamlit app
"""

import streamlit as st
import pandas as pd
from typing import Dict, List, Any, Optional
from app.kpi_dashboard import render_kpi_dashboard


def render_sidebar():
    """Render sidebar navigation with icon-based menu"""
    st.sidebar.markdown(
        """
        <div style='text-align: center; padding: 1rem 0;'>
            <h1 style='font-size: 1.8rem; margin: 0; background: linear-gradient(135deg, #00D4FF 0%, #8B5CF6 100%);
                       -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;'>
                🤖 AI BI Platform
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.sidebar.markdown("---")
    
    # Icon-based navigation
    pages = {
        "📊 Dashboard": "📊 Upload Data",
        "🔎 EDA": "🔍 EDA Dashboard",
        "🧠 AutoML": "🤖 ML Predictions",
        "👥 Segmentation": "👥 Customer Segmentation",
        "🔮 Forecasting": "📈 Forecasting",
        "🤖 AI Insights": "🧠 AI Insights",
        "📄 AI Report": "📄 AI Report Generator"
    }
    
    selected_short = st.sidebar.radio(
        "Navigate",
        options=list(pages.keys()),
        label_visibility="collapsed"
    )
    
    page = pages[selected_short]
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style='padding: 1rem; background: rgba(0, 212, 255, 0.05); border-radius: 8px; border-left: 3px solid #00D4FF;'>
            <h4 style='color: #00D4FF; margin-top: 0;'>About</h4>
            <p style='color: #8B949E; font-size: 0.9rem; margin-bottom: 0;'>
                AI-powered Business Intelligence Platform<br><br>
                Upload your data and get instant analytics, ML predictions, 
                forecasting, and AI-generated insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    return page


def render_data_upload():
    """Render data upload section"""
    st.title("📊 Upload Data")
    st.markdown("Upload your CSV file to get started")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file with your business data"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state['df'] = df
            st.session_state['file_name'] = uploaded_file.name
            
            st.success(f"✅ File '{uploaded_file.name}' uploaded successfully!")
            
            # Display dataset info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", f"{len(df):,}")
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Size", f"{uploaded_file.size / 1024:.2f} KB")
            
            # Display preview
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Column info
            with st.expander("📋 Column Information"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Data Type': [str(dtype) for dtype in df.dtypes],
                    'Non-Null Count': df.count().values,
                    'Null Count': df.isnull().sum().values
                })
                st.dataframe(col_info, use_container_width=True)
            
            return df
        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            return None
    
    return None


def render_eda_dashboard(df: pd.DataFrame):
    """Render EDA dashboard"""
    st.title("🔍 Exploratory Data Analysis")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    # Render KPI Dashboard
    render_kpi_dashboard(df)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Summary statistics
    st.subheader("📊 Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        st.metric("Numeric Columns", len(numeric_cols))
    with col4:
        missing_total = df.isnull().sum().sum()
        st.metric("Missing Values", missing_total)
    
    # Missing values report
    from backend.preprocessing import get_missing_values_report
    missing_report = get_missing_values_report(df)
    
    if len(missing_report) > 0:
        st.subheader("⚠️ Missing Values Report")
        from app.charts import plot_missing_values
        fig_missing = plot_missing_values(missing_report)
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.plotly_chart(fig_missing, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)
        st.dataframe(missing_report, use_container_width=True)
    else:
        st.success("✅ No missing values found!")
    
    # Correlation heatmap
    if len(numeric_cols) >= 2:
        st.subheader("🔗 Correlation Heatmap")
        from backend.eda import calculate_correlation_matrix
        corr_matrix = calculate_correlation_matrix(df)
        
        if not corr_matrix.empty:
            from app.charts import plot_correlation_heatmap
            fig_corr = plot_correlation_heatmap(corr_matrix)
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.plotly_chart(fig_corr, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Distribution plots
    if numeric_cols:
        st.subheader("📈 Distribution Plots")
        selected_col = st.selectbox("Select column for distribution", numeric_cols)
        
        if selected_col:
            from app.charts import plot_distribution
            fig_dist = plot_distribution(df, selected_col)
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.plotly_chart(fig_dist, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Categorical analysis
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if categorical_cols:
        st.subheader("📊 Categorical Analysis")
        selected_cat_col = st.selectbox("Select categorical column", categorical_cols)
        
        if selected_cat_col:
            value_counts = df[selected_cat_col].value_counts().head(10)
            st.bar_chart(value_counts)


def render_ml_predictions(df: pd.DataFrame):
    """Render ML predictions section"""
    st.title("🤖 Machine Learning Predictions")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    st.subheader("Model Training Configuration")
    
    # Select target column
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    all_cols = numeric_cols + categorical_cols
    
    target_column = st.selectbox(
        "Select Target Column",
        options=['Auto-detect'] + all_cols,
        help="Column to predict"
    )
    
    if target_column == 'Auto-detect':
        target_column = None
    
    if st.button("🚀 Train Models (AutoML)", type="primary"):
        # AI thinking animation
        status_placeholder = st.empty()
        
        thinking_messages = [
            "🧠 AI analyzing data patterns...",
            "🔎 Detecting optimal features...",
            "⚙️ Training multiple models...",
            "📊 Comparing model performance...",
            "✨ Selecting best model..."
        ]
        
        try:
            from backend.models import auto_train_models
            from utils.helpers import prepare_data_for_ml
            
            X, y = prepare_data_for_ml(df, target_column)
            
            # Show animated status messages
            for i, msg in enumerate(thinking_messages):
                status_placeholder.markdown(
                    f'<div class="ai-thinking">{msg}</div>',
                    unsafe_allow_html=True
                )
                import time
                time.sleep(0.8)
            
            results = auto_train_models(X, y)
            
            st.session_state['ml_results'] = results
            st.session_state['ml_features'] = X.columns.tolist()
            st.session_state['ml_target'] = target_column if target_column else df.columns[-1]
            
            status_placeholder.empty()
            st.success("✅ AutoML training completed successfully!")
            
        except Exception as e:
            status_placeholder.empty()
            st.error(f"Error training models: {str(e)}")
            return
    
    # Display results
    if 'ml_results' in st.session_state:
        results = st.session_state['ml_results']
        
        # Model Comparison Table
        if 'best_model' in results:
            st.subheader("🏆 Model Comparison & Best Model Selection")
            
            comparison_data = []
            for model_name, model_results in results.items():
                if model_name in ['best_model', 'best_score'] or 'error' in model_results:
                    continue
                
                row = {'Model': model_name.replace('_', ' ').title()}
                
                if 'accuracy' in model_results:
                    row['Accuracy'] = f"{model_results['accuracy']:.2%}"
                if 'roc_auc' in model_results:
                    row['ROC-AUC'] = f"{model_results['roc_auc']:.3f}"
                if 'r2' in model_results:
                    row['R² Score'] = f"{model_results['r2']:.3f}"
                if 'rmse' in model_results:
                    row['RMSE'] = f"{model_results['rmse']:.2f}"
                
                comparison_data.append(row)
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
                
                best_model_name = results['best_model'].replace('_', ' ').title()
                st.success(f"🎯 **Best Model Selected:** {best_model_name} (Score: {results['best_score']:.4f})")
            
            st.markdown("---")
        
        # Display individual model results
        for model_name, model_results in results.items():
            if model_name in ['best_model', 'best_score']:
                continue
                
            if 'error' in model_results:
                st.error(f"❌ {model_name}: {model_results['error']}")
                continue
            
            # Highlight best model
            is_best = results.get('best_model') == model_name
            title_prefix = "🏆 " if is_best else "📊 "
            
            st.subheader(f"{title_prefix}{model_name.replace('_', ' ').title()}")
            
            if is_best:
                st.info("✨ This is the best performing model (auto-selected by AutoML)")
            
            # Metrics
            col1, col2 = st.columns(2)
            
            with col1:
                if 'accuracy' in model_results:
                    st.metric("Accuracy", f"{model_results['accuracy']:.2%}")
                if 'roc_auc' in model_results:
                    st.metric("ROC-AUC", f"{model_results['roc_auc']:.3f}")
                if 'r2' in model_results:
                    st.metric("R² Score", f"{model_results['r2']:.3f}")
            
            with col2:
                if 'rmse' in model_results:
                    st.metric("RMSE", f"{model_results['rmse']:.2f}")
                if 'mae' in model_results:
                    st.metric("MAE", f"{model_results['mae']:.2f}")
            
            # Explainable AI (XAI) - Feature Importance
            if 'feature_importance' in model_results and 'model' in model_results:
                st.subheader("🔍 Explainable AI (XAI) - Feature Importance")
                
                from backend.models import explain_prediction
                from app.charts import plot_feature_importance
                
                try:
                    feature_names = st.session_state.get('ml_features', list(model_results['feature_importance'].keys()))
                    explanation = explain_prediction(
                        model_results['model'],
                        pd.DataFrame(),  # Not needed for explanation
                        feature_names
                    )
                    
                    if 'error' not in explanation:
                        # Display top contributing features summary
                        st.markdown("**Top Contributing Features:**")
                        st.markdown(f"```\n{explanation['summary']}\n```")
                        
                        # Plot feature importance
                        fig_imp = plot_feature_importance(model_results['feature_importance'])
                        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                        st.plotly_chart(fig_imp, use_container_width=True, config={'displayModeBar': False})
                        st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    # Fallback to simple feature importance plot
                    fig_imp = plot_feature_importance(model_results['feature_importance'])
                    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                    st.plotly_chart(fig_imp, use_container_width=True, config={'displayModeBar': False})
                    st.markdown('</div>', unsafe_allow_html=True)
            
            # Confusion matrix
            if 'confusion_matrix' in model_results:
                st.subheader("📊 Confusion Matrix")
                from app.charts import plot_confusion_matrix
                cm = model_results['confusion_matrix']
                fig_cm = plot_confusion_matrix(cm)
                st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar': False})
                st.markdown('</div>', unsafe_allow_html=True)
            
            # ROC curve
            if 'roc_curve' in model_results:
                st.subheader("📈 ROC Curve")
                from app.charts import plot_roc_curve
                roc_data = model_results['roc_curve']
                auc = model_results.get('roc_auc', None)
                fig_roc = plot_roc_curve(roc_data['fpr'], roc_data['tpr'], auc)
                st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                st.plotly_chart(fig_roc, use_container_width=True, config={'displayModeBar': False})
                st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("---")


def render_clustering(df: pd.DataFrame):
    """Render clustering section"""
    st.title("👥 Customer Segmentation")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    st.subheader("Clustering Configuration")
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) == 0:
        st.error("❌ No numeric columns found for clustering")
        return
    
    selected_cols = st.multiselect(
        "Select columns for clustering",
        options=numeric_cols,
        default=numeric_cols[:min(5, len(numeric_cols))],
        help="Select numeric columns to use for clustering"
    )
    
    n_clusters = st.slider(
        "Number of clusters",
        min_value=2,
        max_value=10,
        value=3,
        help="Number of customer segments to create"
    )
    
    if st.button("🔍 Perform Clustering", type="primary"):
        if len(selected_cols) == 0:
            st.error("Please select at least one column")
        else:
            with st.spinner("Performing clustering..."):
                try:
                    from backend.clustering import perform_kmeans_clustering
                    results = perform_kmeans_clustering(df, n_clusters=n_clusters, columns=selected_cols)
                    
                    st.session_state['clustering_results'] = results
                    st.success("✅ Clustering completed!")
                    
                except Exception as e:
                    st.error(f"Error performing clustering: {str(e)}")
    
    # Display results
    if 'clustering_results' in st.session_state:
        results = st.session_state['clustering_results']
        
        st.subheader("📊 Clustering Results")
        
        # Cluster statistics
        st.write("**Cluster Statistics:**")
        cluster_stats = results['cluster_stats']
        stats_df = pd.DataFrame(cluster_stats).T
        st.dataframe(stats_df, use_container_width=True)
        
        # Visualization
        if results.get('pca_data'):
            from app.charts import plot_clusters_2d
            fig_clusters = plot_clusters_2d(
                results['pca_data'],
                results['cluster_labels'],
                results.get('explained_variance')
            )
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.plotly_chart(fig_clusters, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Clustered data preview
        if 'df_clustered' in results:
            st.subheader("Clustered Data Preview")
            st.dataframe(results['df_clustered'].head(20), use_container_width=True)


def render_forecasting(df: pd.DataFrame):
    """Render forecasting section"""
    st.title("📈 Sales Forecasting")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    st.subheader("Forecast Configuration")
    
    # Detect date columns
    date_cols = []
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower() or df[col].dtype == 'datetime64[ns]':
            date_cols.append(col)
    
    # If no date columns found, show all columns
    if not date_cols:
        date_cols = df.columns.tolist()
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    col1, col2 = st.columns(2)
    
    with col1:
        date_column = st.selectbox(
            "Select Date Column",
            options=date_cols,
            help="Column containing dates"
        )
    
    with col2:
        value_column = st.selectbox(
            "Select Value Column",
            options=numeric_cols,
            help="Column to forecast"
        )
    
    periods = st.slider(
        "Forecast Periods",
        min_value=7,
        max_value=365,
        value=30,
        help="Number of periods to forecast ahead"
    )
    
    method = st.selectbox(
        "Forecasting Method",
        options=['prophet', 'arima'],
        help="Select forecasting algorithm"
    )
    
    if st.button("🔮 Generate Forecast", type="primary"):
        with st.spinner("Generating forecast..."):
            try:
                from backend.forecasting import auto_forecast
                results = auto_forecast(
                    df,
                    date_column=date_column,
                    value_column=value_column,
                    method=method,
                    periods=periods
                )
                
                st.session_state['forecasting_results'] = results
                st.success("✅ Forecast generated successfully!")
                
            except Exception as e:
                st.error(f"Error generating forecast: {str(e)}")
    
    # Display results
    if 'forecasting_results' in st.session_state:
        results = st.session_state['forecasting_results']
        
        st.subheader("📊 Forecast Results")
        
        # Plot forecast
        from app.charts import plot_forecast
        fig_forecast = plot_forecast(
            results['historical'],
            results['forecast']
        )
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.plotly_chart(fig_forecast, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Forecast table
        st.subheader("Forecast Values")
        forecast_df = pd.DataFrame(results['forecast'])
        st.dataframe(forecast_df, use_container_width=True)


def render_ai_insights(df: pd.DataFrame):
    """Render AI insights section"""
    st.title("🧠 AI Insights")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    # Business context input
    context = st.text_area(
        "Business Context (Optional)",
        placeholder="E.g., This is a retail sales dataset from Q1 2024...",
        help="Provide context about your business/dataset for better insights"
    )
    
    if st.button("💡 Generate AI Insights", type="primary"):
        # AI thinking animation
        status_placeholder = st.empty()
        
        thinking_messages = [
            "🧠 AI analyzing patterns...",
            "🔎 Detecting trends...",
            "📊 Generating executive insights...",
            "✨ Finalizing recommendations..."
        ]
        
        try:
            from backend.ai_insights import generate_business_insights
            
            # Show animated status messages
            for i, msg in enumerate(thinking_messages):
                status_placeholder.markdown(
                    f'<div class="ai-thinking">{msg}</div>',
                    unsafe_allow_html=True
                )
                import time
                time.sleep(1.0)
            
            insights = generate_business_insights(df, context=context)
            
            st.session_state['ai_insights'] = insights
            status_placeholder.empty()
            st.success("✅ Insights generated!")
            
        except Exception as e:
            status_placeholder.empty()
            st.error(f"Error generating insights: {str(e)}")
    
    # Display insights
    if 'ai_insights' in st.session_state:
        st.subheader("📊 AI-Generated Insights")
        st.markdown(st.session_state['ai_insights'])
    
    # Natural Language Query
    st.markdown("---")
    st.subheader("🔍 Natural Language Query")
    st.markdown("Ask questions about your data in plain English")
    
    query = st.text_input(
        "Enter your query",
        placeholder="E.g., Show top declining products, What are the top 10 customers by revenue?"
    )
    
    if st.button("🔎 Execute Query"):
        if query:
            with st.spinner("Processing query..."):
                try:
                    from backend.ai_insights import execute_nl_query
                    result = execute_nl_query(query, df)
                    
                    if result['success']:
                        st.success("✅ Query executed successfully!")
                        
                        st.write("**Generated Code:**")
                        st.code(result['code'], language='python')
                        
                        st.write("**Explanation:**")
                        st.info(result.get('explanation', ''))
                        
                        st.write("**Results:**")
                        if isinstance(result['result'], (list, dict)):
                            st.json(result['result'])
                        elif isinstance(result['result'], pd.DataFrame):
                            st.dataframe(result['result'], use_container_width=True)
                        else:
                            st.write(result['result'])
                    else:
                        st.error(f"❌ Error: {result.get('error', 'Unknown error')}")
                        st.code(result.get('code', ''), language='python')
                
                except Exception as e:
                    st.error(f"Error executing query: {str(e)}")


def render_ai_report(df: pd.DataFrame):
    """Render AI report generator with modal"""
    st.title("📄 AI Report Generator")
    
    if df is None:
        st.warning("⚠️ Please upload a dataset first")
        return
    
    st.markdown("Generate a comprehensive business intelligence report powered by AI")
    
    # Generate Report Button
    if st.button("📊 Generate AI Report", type="primary", use_container_width=True):
        # AI thinking animation
        status_placeholder = st.empty()
        
        thinking_messages = [
            "🧠 AI analyzing data patterns...",
            "📊 Compiling EDA insights...",
            "🤖 Processing ML model results...",
            "📈 Analyzing forecasts...",
            "✨ Generating executive summary...",
            "📄 Finalizing comprehensive report..."
        ]
        
        try:
            from backend.ai_insights import generate_ai_report
            from backend.eda import generate_eda_report
            
            # Show animated status messages
            for i, msg in enumerate(thinking_messages):
                status_placeholder.markdown(
                    f'<div class="ai-thinking">{msg}</div>',
                    unsafe_allow_html=True
                )
                import time
                time.sleep(1.2)
            
            # Get EDA results
            eda_results = generate_eda_report(df)
            
            # Get ML results if available
            ml_results = st.session_state.get('ml_results', None)
            clustering_results = st.session_state.get('clustering_results', None)
            forecasting_results = st.session_state.get('forecasting_results', None)
            
            report = generate_ai_report(
                df,
                eda_results=eda_results,
                ml_results=ml_results,
                clustering_results=clustering_results,
                forecasting_results=forecasting_results
            )
            
            st.session_state['ai_report'] = report
            st.session_state['show_report_modal'] = True
            status_placeholder.empty()
            st.success("✅ Report generated successfully!")
            
        except Exception as e:
            status_placeholder.empty()
            st.error(f"Error generating report: {str(e)}")
    
    # Display report in modal-style container
    if 'ai_report' in st.session_state:
        st.markdown("---")
        st.subheader("📄 AI-Generated Executive Report")
        
        # Modal-style container
        st.markdown(
            """
            <div class="glass-card" style="max-height: 600px; overflow-y: auto;">
            """,
            unsafe_allow_html=True
        )
        
        # Report content with styling
        report_html = st.session_state['ai_report'].replace('\n', '<br>')
        st.markdown(
            f"""
            <div style="color: #E6EDF3; line-height: 1.8; padding: 1rem;">
                {report_html}
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Risk Indicators Section
        st.markdown("---")
        st.subheader("⚠️ Risk Indicators & Growth Suggestions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(
                """
                <div class="glass-card">
                    <h4 style="color: #EF4444;">⚠️ Risk Indicators</h4>
                    <ul style="color: #8B949E;">
                        <li>Data quality assessment required</li>
                        <li>Monitor model performance metrics</li>
                        <li>Review missing value patterns</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown(
                """
                <div class="glass-card">
                    <h4 style="color: #22C55E;">📈 Growth Suggestions</h4>
                    <ul style="color: #8B949E;">
                        <li>Leverage top-performing features</li>
                        <li>Focus on high-value segments</li>
                        <li>Implement predictive strategies</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Download button
        st.download_button(
            label="📥 Download Report",
            data=st.session_state['ai_report'],
            file_name="ai_business_report.md",
            mime="text/markdown",
            use_container_width=True
        )

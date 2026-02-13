# 🤖 AI Smart Business Intelligence & Forecasting Platform

A comprehensive, production-level AI-powered Business Intelligence platform that enables users to upload datasets and automatically receive analytics, ML predictions, forecasting, and AI-generated insights.

## 🎯 Features

### 📊 Data Upload & Management
- CSV file upload with automatic data type detection
- Dataset preview and column information
- Data cleaning and preprocessing

### 🔍 Exploratory Data Analysis (EDA)
- Missing values analysis and visualization
- Correlation heatmaps
- Distribution plots for numeric columns
- Categorical feature analysis
- Comprehensive summary statistics

### 🤖 Machine Learning
- **Logistic Regression** for classification tasks
- **Random Forest** for both classification and regression
- Automatic task type detection (classification vs regression)
- Model evaluation metrics:
  - Accuracy, ROC-AUC, Confusion Matrix
  - RMSE, MAE, R² Score (for regression)
- Feature importance visualization

### 👥 Customer Segmentation
- KMeans clustering with optimal cluster selection
- 2D PCA visualization of clusters
- Cluster statistics and analysis
- Interactive cluster exploration

### 📈 Time Series Forecasting
- **Prophet** model for trend and seasonality
- **ARIMA** model as fallback
- Future trend predictions with confidence intervals
- Interactive forecast visualization

### 🧠 AI-Powered Insights
- **OpenAI GPT Integration** for natural language insights
- Business intelligence analysis
- Natural Language Query feature:
  - Ask questions in plain English
  - Automatic conversion to pandas queries
  - Execute and visualize results
- Comprehensive AI Report Generator

## 🏗️ Architecture

```
ai-bi-platform/
│
├── app/                    # Streamlit frontend
│   ├── main.py            # Main application entry point
│   ├── ui_components.py   # UI rendering functions
│   └── charts.py          # Plotly chart generation
│
├── backend/                # Backend modules
│   ├── api.py             # FastAPI REST API
│   ├── preprocessing.py   # Data cleaning & preparation
│   ├── eda.py             # Exploratory Data Analysis
│   ├── models.py          # ML model training
│   ├── clustering.py      # Customer segmentation
│   ├── forecasting.py     # Time series forecasting
│   └── ai_insights.py     # AI/LLM integration
│
├── utils/                  # Utilities
│   ├── config.py          # Configuration settings
│   └── helpers.py         # Helper functions
│
├── data/                   # Data storage directory
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
cd ai-bi-platform
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure OpenAI API Key (Optional but Recommended)
For AI insights and natural language queries, set your OpenAI API key:

**Windows:**
```bash
set OPENAI_API_KEY=your_api_key_here
```

**Linux/Mac:**
```bash
export OPENAI_API_KEY=your_api_key_here
```

Or create a `.env` file in the project root:
```
OPENAI_API_KEY=your_api_key_here
```

### Step 5: Run the Application

**Option A: Streamlit App (Recommended for UI)**
```bash
streamlit run app/main.py
```

**Option B: FastAPI Backend (For API access)**
```bash
cd backend
python api.py
```
Then access API docs at: `http://localhost:8000/docs`

## 📖 Usage Guide

### 1. Upload Data
1. Navigate to "📊 Upload Data" in the sidebar
2. Upload your CSV file
3. Review the dataset preview and column information

### 2. Explore Data (EDA)
1. Go to "🔍 EDA Dashboard"
2. View missing values, correlations, and distributions
3. Analyze categorical features

### 3. Train ML Models
1. Navigate to "🤖 ML Predictions"
2. Select target column (or use auto-detect)
3. Click "Train Models"
4. Review accuracy, ROC curves, and feature importance

### 4. Customer Segmentation
1. Go to "👥 Customer Segmentation"
2. Select numeric columns for clustering
3. Choose number of clusters
4. Visualize segments in 2D space

### 5. Generate Forecasts
1. Navigate to "📈 Forecasting"
2. Select date and value columns
3. Choose forecast periods and method
4. View future predictions with confidence intervals

### 6. Get AI Insights
1. Go to "🧠 AI Insights"
2. Optionally provide business context
3. Generate insights or ask natural language queries
4. Example queries:
   - "Show top declining products"
   - "What are the top 10 customers by revenue?"
   - "Which products have the highest profit margin?"

### 7. Generate AI Report
1. Navigate to "📄 AI Report Generator"
2. Click "Generate AI Report"
3. Download comprehensive business intelligence report

## 🔧 Configuration

Edit `utils/config.py` to customize:
- Model parameters
- Clustering settings
- Forecast periods
- UI settings

## 📦 Dependencies

### Core
- **Streamlit**: Web app framework
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing

### Data Science
- **scikit-learn**: Machine learning
- **Matplotlib/Seaborn**: Static plotting
- **Plotly**: Interactive visualizations

### Forecasting
- **Prophet**: Facebook's forecasting tool
- **statsmodels**: ARIMA models

### AI/LLM
- **OpenAI**: GPT API integration

### API
- **FastAPI**: REST API framework
- **Uvicorn**: ASGI server

## 🎨 UI Features

- **Modern Sidebar Navigation**: Easy access to all features
- **Interactive Charts**: Plotly visualizations
- **Responsive Layout**: Works on different screen sizes
- **Real-time Processing**: Instant feedback on operations
- **Session State Management**: Data persists across pages

## 🔒 Security Notes

- Never commit API keys to version control
- Use environment variables for sensitive data
- Validate user inputs in production
- Consider rate limiting for API endpoints

## 🐛 Troubleshooting

### Prophet Installation Issues
If Prophet fails to install, try:
```bash
pip install prophet --no-cache-dir
```

### OpenAI API Errors
- Verify your API key is set correctly
- Check your OpenAI account has credits
- Ensure you're using a valid model name

### Memory Issues
- For large datasets (>100MB), consider sampling
- Use data types optimization (e.g., `pd.to_numeric()`)
- Process data in chunks if needed

## 📝 Example Dataset

The platform works with any CSV file. Example columns:
- Sales data: Date, Product, Revenue, Quantity
- Customer data: CustomerID, Age, Income, PurchaseHistory
- Time series: Date, Value, Category

## 🚧 Future Enhancements

- [ ] Database integration for data persistence
- [ ] More ML models (XGBoost, Neural Networks)
- [ ] Real-time data streaming
- [ ] Multi-user support with authentication
- [ ] Export reports to PDF/Excel
- [ ] Custom model training interface
- [ ] Advanced visualization options

## 📄 License

This project is open source and available for educational and commercial use.

## 👥 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## 📧 Support

For issues, questions, or contributions, please open an issue on the project repository.

---

**Built with ❤️ using Streamlit, FastAPI, and OpenAI**

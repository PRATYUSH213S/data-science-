# 🚀 Quick Start Guide

Get up and running with the AI BI Platform in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If Prophet installation fails, try:
```bash
pip install prophet --no-cache-dir
```

## Step 2: Set Up OpenAI API Key (Optional but Recommended)

Create a `.env` file in the project root:
```
OPENAI_API_KEY=your_api_key_here
```

Or set environment variable:
```bash
# Windows
set OPENAI_API_KEY=your_api_key_here

# Linux/Mac
export OPENAI_API_KEY=your_api_key_here
```

**Why?** The AI insights, natural language queries, and report generation features require OpenAI API.

## Step 3: Generate Sample Data (Optional)

```bash
python generate_sample_data.py
```

This creates two sample CSV files in the `data/` folder:
- `sample_sales_data.csv` - Sales dataset with dates, products, customers
- `sample_customer_data.csv` - Customer segmentation dataset

## Step 4: Run the Application

```bash
streamlit run app/main.py
```

Or use the convenience script:
```bash
python run_app.py
```

The app will open in your browser at `http://localhost:8501`

## Step 5: Upload Your Data

1. Click "📊 Upload Data" in the sidebar
2. Upload your CSV file
3. Explore the features!

## 🎯 Quick Feature Tour

### 1. EDA Dashboard
- View missing values
- See correlation heatmaps
- Explore distributions

### 2. ML Predictions
- Select target column
- Train Logistic Regression & Random Forest
- View accuracy, ROC curves, feature importance

### 3. Customer Segmentation
- Select numeric columns
- Choose number of clusters
- Visualize segments

### 4. Forecasting
- Select date and value columns
- Choose Prophet or ARIMA
- View future predictions

### 5. AI Insights
- Generate business insights
- Ask natural language questions
- Example: "Show top declining products"

### 6. AI Report
- Generate comprehensive report
- Download as markdown

## 💡 Tips

1. **Start with sample data** to understand the platform
2. **Clean your data first** - remove obvious errors
3. **Use numeric columns** for ML and clustering
4. **Date columns** are needed for forecasting
5. **Provide context** in AI insights for better results

## 🐛 Common Issues

### Import Errors
Make sure you're running from the project root directory.

### Prophet Not Installing
Try: `pip install prophet --no-cache-dir`

### OpenAI API Errors
- Check your API key is correct
- Verify you have credits in your OpenAI account
- Check internet connection

### Memory Issues
For large datasets (>100MB), consider:
- Sampling your data
- Using fewer features
- Processing in chunks

## 📚 Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the code structure
- Customize models and parameters in `utils/config.py`
- Add your own features!

---

**Happy Analyzing! 🎉**

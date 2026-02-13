"""
Configuration file for AI BI Platform
Contains all settings and constants
"""

import os
from pathlib import Path

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# OpenAI API Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # Using cost-effective model

# ML Model Settings
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Clustering Settings
MAX_CLUSTERS = 10
DEFAULT_CLUSTERS = 3

# Forecasting Settings
FORECAST_PERIODS = 30  # Days to forecast ahead
FORECAST_FREQ = 'D'  # Daily frequency

# File Upload Settings
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = ['.csv']

# UI Settings
CHART_HEIGHT = 500
CHART_WIDTH = 800

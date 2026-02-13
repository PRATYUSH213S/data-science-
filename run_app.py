"""
Quick start script for the AI BI Platform
Run this file to start the Streamlit application
"""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    # Get the directory of this script
    script_dir = Path(__file__).parent
    app_path = script_dir / "app" / "main.py"
    
    # Run streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])

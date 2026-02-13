"""
Generate sample dataset for testing the AI BI Platform
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_sample_sales_data(n_rows=1000):
    """Generate sample sales dataset"""
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate dates
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=x) for x in range(n_rows)]
    
    # Generate products
    products = ['Product A', 'Product B', 'Product C', 'Product D', 'Product E']
    
    # Generate customers
    customers = [f'Customer_{i:03d}' for i in range(1, 101)]
    
    # Generate regions
    regions = ['North', 'South', 'East', 'West', 'Central']
    
    # Generate data
    data = {
        'Date': np.random.choice(dates, n_rows),
        'Product': np.random.choice(products, n_rows),
        'Customer': np.random.choice(customers, n_rows),
        'Region': np.random.choice(regions, n_rows),
        'Quantity': np.random.randint(1, 100, n_rows),
        'Unit_Price': np.random.uniform(10, 500, n_rows).round(2),
        'Discount': np.random.uniform(0, 0.3, n_rows).round(2),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate revenue
    df['Revenue'] = (df['Quantity'] * df['Unit_Price'] * (1 - df['Discount'])).round(2)
    
    # Calculate profit (assume 30% margin)
    df['Profit'] = (df['Revenue'] * 0.3).round(2)
    
    # Add some missing values (5%)
    missing_indices = np.random.choice(df.index, size=int(n_rows * 0.05), replace=False)
    df.loc[missing_indices, 'Discount'] = np.nan
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    return df


def generate_sample_customer_data(n_rows=500):
    """Generate sample customer dataset"""
    
    np.random.seed(42)
    
    data = {
        'CustomerID': [f'CUST_{i:04d}' for i in range(1, n_rows + 1)],
        'Age': np.random.randint(18, 80, n_rows),
        'Annual_Income': np.random.uniform(30000, 150000, n_rows).round(0),
        'Spending_Score': np.random.randint(1, 100, n_rows),
        'Total_Purchases': np.random.randint(0, 50, n_rows),
        'Total_Spent': np.random.uniform(100, 10000, n_rows).round(2),
        'Gender': np.random.choice(['Male', 'Female'], n_rows),
        'City': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], n_rows),
    }
    
    df = pd.DataFrame(data)
    
    return df


if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate sales data
    sales_df = generate_sample_sales_data(1000)
    sales_df.to_csv('data/sample_sales_data.csv', index=False)
    print("✅ Generated sample_sales_data.csv")
    print(f"   Shape: {sales_df.shape}")
    print(f"   Columns: {', '.join(sales_df.columns)}")
    
    # Generate customer data
    customer_df = generate_sample_customer_data(500)
    customer_df.to_csv('data/sample_customer_data.csv', index=False)
    print("\n✅ Generated sample_customer_data.csv")
    print(f"   Shape: {customer_df.shape}")
    print(f"   Columns: {', '.join(customer_df.columns)}")
    
    print("\n📊 Sample datasets ready! Upload them in the app to get started.")

"""
Clustering module for customer segmentation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils.helpers import get_numeric_columns
from utils.config import DEFAULT_CLUSTERS, RANDOM_STATE


def prepare_data_for_clustering(df: pd.DataFrame, columns: List[str] = None) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Prepare data for clustering
    
    Args:
        df: Input DataFrame
        columns: List of columns to use (if None, uses all numeric columns)
        
    Returns:
        Scaled DataFrame and scaler object
    """
    if columns is None:
        columns = get_numeric_columns(df)
    
    if len(columns) == 0:
        raise ValueError("No numeric columns found for clustering")
    
    # Select and clean data
    data = df[columns].copy()
    data = data.fillna(data.median())
    
    # Scale data
    scaler = StandardScaler()
    data_scaled = pd.DataFrame(
        scaler.fit_transform(data),
        columns=columns,
        index=data.index
    )
    
    return data_scaled, scaler


def find_optimal_clusters(data: pd.DataFrame, max_clusters: int = 10) -> Dict[int, float]:
    """
    Find optimal number of clusters using elbow method
    
    Args:
        data: Scaled DataFrame
        max_clusters: Maximum number of clusters to test
        
    Returns:
        Dictionary mapping cluster count to inertia
    """
    inertias = {}
    
    for k in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        kmeans.fit(data)
        inertias[k] = kmeans.inertia_
    
    return inertias


def perform_kmeans_clustering(df: pd.DataFrame, n_clusters: int = None, columns: List[str] = None) -> Dict[str, any]:
    """
    Perform KMeans clustering
    
    Args:
        df: Input DataFrame
        n_clusters: Number of clusters (if None, uses default)
        columns: List of columns to use for clustering
        
    Returns:
        Dictionary with clustering results
    """
    if n_clusters is None:
        n_clusters = DEFAULT_CLUSTERS
    
    # Prepare data
    data_scaled, scaler = prepare_data_for_clustering(df, columns)
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans.fit_predict(data_scaled)
    
    # Add cluster labels to original dataframe
    df_clustered = df.copy()
    df_clustered['Cluster'] = cluster_labels
    
    # Calculate cluster centers in original scale
    cluster_centers_scaled = kmeans.cluster_centers_
    cluster_centers_original = scaler.inverse_transform(cluster_centers_scaled)
    
    # Get cluster statistics
    cluster_stats = {}
    numeric_cols = get_numeric_columns(df)
    
    for cluster_id in range(n_clusters):
        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
        cluster_stats[cluster_id] = {
            'size': len(cluster_data),
            'percentage': len(cluster_data) / len(df_clustered) * 100,
            'means': {col: cluster_data[col].mean() for col in numeric_cols} if numeric_cols else {}
        }
    
    # PCA for visualization (if more than 2 dimensions)
    pca_data = None
    pca_components = None
    if data_scaled.shape[1] > 2:
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        pca_data = pca.fit_transform(data_scaled)
        pca_components = pca.components_
        explained_variance = pca.explained_variance_ratio_
    else:
        pca_data = data_scaled.values
        explained_variance = [1.0, 1.0]
    
    results = {
        'model': kmeans,
        'scaler': scaler,
        'cluster_labels': cluster_labels.tolist(),
        'df_clustered': df_clustered,
        'n_clusters': n_clusters,
        'inertia': kmeans.inertia_,
        'cluster_stats': cluster_stats,
        'cluster_centers': cluster_centers_original.tolist(),
        'pca_data': pca_data.tolist() if pca_data is not None else None,
        'pca_components': pca_components.tolist() if pca_components is not None else None,
        'explained_variance': explained_variance.tolist() if isinstance(explained_variance, np.ndarray) else explained_variance
    }
    
    return results

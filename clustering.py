"""
Clustering Module for Data Mining Dashboard
Implements: K-Means, DBSCAN, Hierarchical Clustering
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage


def preprocess_data(df, features):
    """
    Preprocess data for clustering: extract features, handle NaN, scale
    
    Args:
        df: pandas DataFrame
        features: list of column names to use for clustering
    
    Returns:
        X_scaled: scaled feature matrix
        X_original: original feature matrix (for plotting)
        scaler: fitted StandardScaler object
    """
    # Extract features
    X = df[features].values
    
    # Remove rows with NaN
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    
    if len(X) == 0:
        raise ValueError("No valid data after removing NaN values")
    
    # Store original data for visualization
    X_original = X.copy()
    
    # Standardize features (important for DBSCAN and distance-based clustering)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, X_original, scaler


def kmeans_clustering(X, n_clusters=3, random_state=42):
    """
    Perform K-Means clustering
    
    Args:
        X: feature matrix (scaled)
        n_clusters: number of clusters (default 3)
        random_state: random seed for reproducibility
    
    Returns:
        labels: cluster labels for each point
        model: fitted KMeans model
        metrics: dict with clustering quality metrics
    """
    # Fit K-Means
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    
    # Calculate metrics
    metrics = calculate_metrics(X, labels)
    metrics['n_clusters'] = n_clusters
    metrics['method'] = 'K-Means'
    
    return labels, model, metrics


def dbscan_clustering(X, eps=0.5, min_samples=5):
    """
    Perform DBSCAN clustering
    
    Args:
        X: feature matrix (scaled)
        eps: maximum distance between two samples for them to be in same neighborhood
        min_samples: minimum number of samples in a neighborhood to be a core point
    
    Returns:
        labels: cluster labels for each point (-1 for noise)
        model: fitted DBSCAN model
        metrics: dict with clustering quality metrics
    """
    # Fit DBSCAN
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    
    # Calculate metrics (only if we have more than 1 cluster)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    if n_clusters > 1:
        metrics = calculate_metrics(X, labels)
    else:
        metrics = {
            'silhouette_score': None,
            'davies_bouldin_score': None,
            'calinski_harabasz_score': None
        }
    
    metrics['n_clusters'] = n_clusters
    metrics['n_noise'] = n_noise
    metrics['method'] = 'DBSCAN'
    
    return labels, model, metrics


def hierarchical_clustering(X, n_clusters=3, linkage_method='ward'):
    """
    Perform Hierarchical (Agglomerative) Clustering
    
    Args:
        X: feature matrix (scaled)
        n_clusters: number of clusters
        linkage_method: 'ward', 'complete', 'average', or 'single'
    
    Returns:
        labels: cluster labels for each point
        model: fitted AgglomerativeClustering model
        metrics: dict with clustering quality metrics
    """
    # Fit Hierarchical Clustering
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    labels = model.fit_predict(X)
    
    # Calculate metrics
    metrics = calculate_metrics(X, labels)
    metrics['n_clusters'] = n_clusters
    metrics['linkage_method'] = linkage_method
    metrics['method'] = 'Hierarchical Clustering'
    
    return labels, model, metrics


def calculate_metrics(X, labels):
    """
    Calculate clustering quality metrics
    
    Args:
        X: feature matrix
        labels: cluster labels
    
    Returns:
        dict with metrics
    """
    metrics = {}
    
    # Filter out noise points (label = -1) for DBSCAN
    valid_mask = labels != -1
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]
    
    n_clusters = len(set(labels_valid))
    
    # Need at least 2 clusters and 2 samples per cluster for meaningful metrics
    if n_clusters > 1 and len(X_valid) > n_clusters:
        try:
            # Silhouette Score (higher is better, range: -1 to 1)
            metrics['silhouette_score'] = float(silhouette_score(X_valid, labels_valid))
        except:
            metrics['silhouette_score'] = None
        
        try:
            # Davies-Bouldin Index (lower is better, minimum: 0)
            metrics['davies_bouldin_score'] = float(davies_bouldin_score(X_valid, labels_valid))
        except:
            metrics['davies_bouldin_score'] = None
        
        try:
            # Calinski-Harabasz Index (higher is better)
            metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(X_valid, labels_valid))
        except:
            metrics['calinski_harabasz_score'] = None
    else:
        metrics['silhouette_score'] = None
        metrics['davies_bouldin_score'] = None
        metrics['calinski_harabasz_score'] = None
    
    return metrics


def auto_tune_kmeans(X, max_clusters=10):
    """
    Automatically determine optimal number of clusters for K-Means using elbow method
    
    Args:
        X: feature matrix (scaled)
        max_clusters: maximum number of clusters to try
    
    Returns:
        optimal_k: recommended number of clusters
        inertias: list of inertia values for each k
    """
    inertias = []
    silhouette_scores = []
    
    K_range = range(2, min(max_clusters + 1, len(X)))
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        
        if k > 1:
            silhouette_scores.append(silhouette_score(X, labels))
    
    # Simple heuristic: choose k with best silhouette score
    if silhouette_scores:
        optimal_k = K_range[np.argmax(silhouette_scores)]
    else:
        optimal_k = 3  # default
    
    return optimal_k, inertias


def auto_tune_dbscan(X, n_samples=10):
    """
    Automatically determine optimal eps for DBSCAN using k-distance graph
    
    Args:
        X: feature matrix (scaled)
        n_samples: number of samples for min_samples parameter
    
    Returns:
        optimal_eps: recommended eps value
        min_samples: recommended min_samples value
    """
    from sklearn.neighbors import NearestNeighbors
    
    # Calculate k-distance (k = min_samples)
    min_samples = max(4, int(np.log(len(X))))  # Rule of thumb: min_samples = ln(n)
    
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    
    # Sort distances
    distances = np.sort(distances[:, min_samples - 1], axis=0)
    
    # Use elbow point as eps (simple heuristic: use 90th percentile)
    optimal_eps = float(np.percentile(distances, 90))
    
    return optimal_eps, min_samples


def perform_clustering(df, features, method='kmeans', **kwargs):
    """
    Main function to perform clustering with specified method
    
    Args:
        df: pandas DataFrame
        features: list of column names
        method: 'kmeans', 'dbscan', or 'hierarchical'
        **kwargs: method-specific parameters
    
    Returns:
        labels: cluster labels
        X_original: original feature matrix
        metrics: clustering metrics
        model: fitted model
    """
    # Debug: Log the method being used
    print(f"🔍 perform_clustering called with method: '{method}'")
    
    # Preprocess data
    X_scaled, X_original, scaler = preprocess_data(df, features)
    
    # Perform clustering based on method
    if method == 'kmeans':
        n_clusters = kwargs.get('n_clusters', 3)
        labels, model, metrics = kmeans_clustering(X_scaled, n_clusters=n_clusters)
    
    elif method == 'dbscan':
        # Auto-tune if parameters not provided
        if 'eps' not in kwargs or 'min_samples' not in kwargs:
            eps, min_samples = auto_tune_dbscan(X_scaled)
            kwargs['eps'] = kwargs.get('eps', eps)
            kwargs['min_samples'] = kwargs.get('min_samples', min_samples)
        
        labels, model, metrics = dbscan_clustering(
            X_scaled,
            eps=kwargs.get('eps', 0.5),
            min_samples=kwargs.get('min_samples', 5)
        )
    
    elif method == 'hierarchical':
        n_clusters = kwargs.get('n_clusters', 3)
        linkage_method = kwargs.get('linkage', 'ward')
        labels, model, metrics = hierarchical_clustering(
            X_scaled,
            n_clusters=n_clusters,
            linkage_method=linkage_method
        )
    
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    
    return labels, X_original, metrics, model


def generate_cluster_summary(df, features, labels):
    """
    Generate summary statistics for each cluster
    
    Args:
        df: pandas DataFrame
        features: list of column names
        labels: cluster labels
    
    Returns:
        summary_dict: dict with cluster summaries
    """
    X = df[features].values
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    
    summary_dict = {}
    unique_labels = sorted(set(labels))
    
    for label in unique_labels:
        if label == -1:
            cluster_name = "Noise"
        else:
            cluster_name = f"Cluster {label}"
        
        cluster_mask = labels == label
        cluster_data = X[cluster_mask]
        
        summary_dict[cluster_name] = {
            'count': int(np.sum(cluster_mask)),
            'percentage': float(np.sum(cluster_mask) / len(labels) * 100),
            'means': {feat: float(cluster_data[:, i].mean()) for i, feat in enumerate(features)},
            'stds': {feat: float(cluster_data[:, i].std()) for i, feat in enumerate(features)}
        }
    
    return summary_dict


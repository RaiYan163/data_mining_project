"""
Prediction Module for Data Mining Dashboard
Implements: Linear Regression, Logistic Regression, Decision Tree, Random Forest, SVM
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')


def preprocess_prediction_data(df, input_features, target):
    """
    Preprocess data for prediction: extract features, handle NaN, split data
    
    Args:
        df: pandas DataFrame
        input_features: list of input column names
        target: target column name
    
    Returns:
        X_train, X_test, y_train, y_test, scaler, is_classification
    """
    # Extract features and target
    X = df[input_features].values
    y = df[target].values
    
    # Remove rows with NaN
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X = X[mask]
    y = y[mask]
    
    if len(X) == 0:
        raise ValueError("No valid data after removing NaN values")
    
    # Determine if this is a classification or regression problem
    # Classification if target has <= 10 unique values or is categorical
    unique_targets = len(np.unique(y))
    is_classification = unique_targets <= 10
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data (80% train, 20% test)
    if len(X) < 10:
        # Too small for split, use all data for both train and test
        X_train, X_test = X_scaled, X_scaled
        y_train, y_test = y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
    
    return X_train, X_test, y_train, y_test, scaler, is_classification


def linear_regression_model(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Linear Regression model
    
    Args:
        X_train, X_test: training and test features
        y_train, y_test: training and test targets
    
    Returns:
        model: trained model
        metrics: dict with evaluation metrics
        predictions: predictions on test set
    """
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'method': 'Linear Regression',
        'type': 'regression',
        'train_r2': float(r2_score(y_train, y_train_pred)),
        'test_r2': float(r2_score(y_test, y_test_pred)),
        'train_mse': float(mean_squared_error(y_train, y_train_pred)),
        'test_mse': float(mean_squared_error(y_test, y_test_pred)),
        'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
        'test_mae': float(mean_absolute_error(y_test, y_test_pred)),
        'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    }
    
    # Add coefficients
    if hasattr(model, 'coef_'):
        metrics['coefficients'] = model.coef_.tolist()
        metrics['intercept'] = float(model.intercept_)
    
    return model, metrics, y_test_pred


def logistic_regression_model(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Logistic Regression model (for classification)
    
    Args:
        X_train, X_test: training and test features
        y_train, y_test: training and test targets
    
    Returns:
        model: trained model
        metrics: dict with evaluation metrics
        predictions: predictions on test set
    """
    # Train model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'method': 'Logistic Regression',
        'type': 'classification',
        'train_accuracy': float(accuracy_score(y_train, y_train_pred)),
        'test_accuracy': float(accuracy_score(y_test, y_test_pred)),
        'train_precision': float(precision_score(y_train, y_train_pred, average='weighted', zero_division=0)),
        'test_precision': float(precision_score(y_test, y_test_pred, average='weighted', zero_division=0)),
        'train_recall': float(recall_score(y_train, y_train_pred, average='weighted', zero_division=0)),
        'test_recall': float(recall_score(y_test, y_test_pred, average='weighted', zero_division=0)),
        'train_f1': float(f1_score(y_train, y_train_pred, average='weighted', zero_division=0)),
        'test_f1': float(f1_score(y_test, y_test_pred, average='weighted', zero_division=0))
    }
    
    # Add confusion matrix
    try:
        cm = confusion_matrix(y_test, y_test_pred)
        metrics['confusion_matrix'] = cm.tolist()
    except:
        pass
    
    return model, metrics, y_test_pred


def decision_tree_model(X_train, X_test, y_train, y_test, is_classification=False):
    """
    Train and evaluate Decision Tree model (regression or classification)
    
    Args:
        X_train, X_test: training and test features
        y_train, y_test: training and test targets
        is_classification: whether this is a classification task
    
    Returns:
        model: trained model
        metrics: dict with evaluation metrics
        predictions: predictions on test set
    """
    # Train model
    if is_classification:
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Decision Tree (Classification)',
            'type': 'classification',
            'train_accuracy': float(accuracy_score(y_train, y_train_pred)),
            'test_accuracy': float(accuracy_score(y_test, y_test_pred)),
            'train_precision': float(precision_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_precision': float(precision_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_recall': float(recall_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_recall': float(recall_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_f1': float(f1_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_f1': float(f1_score(y_test, y_test_pred, average='weighted', zero_division=0))
        }
        
        # Add confusion matrix
        try:
            cm = confusion_matrix(y_test, y_test_pred)
            metrics['confusion_matrix'] = cm.tolist()
        except:
            pass
    else:
        model = DecisionTreeRegressor(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Decision Tree (Regression)',
            'type': 'regression',
            'train_r2': float(r2_score(y_train, y_train_pred)),
            'test_r2': float(r2_score(y_test, y_test_pred)),
            'train_mse': float(mean_squared_error(y_train, y_train_pred)),
            'test_mse': float(mean_squared_error(y_test, y_test_pred)),
            'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
            'test_mae': float(mean_absolute_error(y_test, y_test_pred)),
            'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        }
    
    # Add feature importance
    if hasattr(model, 'feature_importances_'):
        metrics['feature_importance'] = model.feature_importances_.tolist()
    
    return model, metrics, y_test_pred


def random_forest_model(X_train, X_test, y_train, y_test, is_classification=False):
    """
    Train and evaluate Random Forest model (regression or classification)
    
    Args:
        X_train, X_test: training and test features
        y_train, y_test: training and test targets
        is_classification: whether this is a classification task
    
    Returns:
        model: trained model
        metrics: dict with evaluation metrics
        predictions: predictions on test set
    """
    # Train model
    if is_classification:
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Random Forest (Classification)',
            'type': 'classification',
            'n_estimators': 100,
            'train_accuracy': float(accuracy_score(y_train, y_train_pred)),
            'test_accuracy': float(accuracy_score(y_test, y_test_pred)),
            'train_precision': float(precision_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_precision': float(precision_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_recall': float(recall_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_recall': float(recall_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_f1': float(f1_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_f1': float(f1_score(y_test, y_test_pred, average='weighted', zero_division=0))
        }
        
        # Add confusion matrix
        try:
            cm = confusion_matrix(y_test, y_test_pred)
            metrics['confusion_matrix'] = cm.tolist()
        except:
            pass
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Random Forest (Regression)',
            'type': 'regression',
            'n_estimators': 100,
            'train_r2': float(r2_score(y_train, y_train_pred)),
            'test_r2': float(r2_score(y_test, y_test_pred)),
            'train_mse': float(mean_squared_error(y_train, y_train_pred)),
            'test_mse': float(mean_squared_error(y_test, y_test_pred)),
            'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
            'test_mae': float(mean_absolute_error(y_test, y_test_pred)),
            'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        }
    
    # Add feature importance
    if hasattr(model, 'feature_importances_'):
        metrics['feature_importance'] = model.feature_importances_.tolist()
    
    return model, metrics, y_test_pred


def svm_model(X_train, X_test, y_train, y_test, is_classification=False):
    """
    Train and evaluate Support Vector Machine model (regression or classification)
    
    Args:
        X_train, X_test: training and test features
        y_train, y_test: training and test targets
        is_classification: whether this is a classification task
    
    Returns:
        model: trained model
        metrics: dict with evaluation metrics
        predictions: predictions on test set
    """
    # Train model
    if is_classification:
        model = SVC(kernel='rbf', random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Support Vector Machine (Classification)',
            'type': 'classification',
            'kernel': 'rbf',
            'train_accuracy': float(accuracy_score(y_train, y_train_pred)),
            'test_accuracy': float(accuracy_score(y_test, y_test_pred)),
            'train_precision': float(precision_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_precision': float(precision_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_recall': float(recall_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_recall': float(recall_score(y_test, y_test_pred, average='weighted', zero_division=0)),
            'train_f1': float(f1_score(y_train, y_train_pred, average='weighted', zero_division=0)),
            'test_f1': float(f1_score(y_test, y_test_pred, average='weighted', zero_division=0))
        }
        
        # Add confusion matrix
        try:
            cm = confusion_matrix(y_test, y_test_pred)
            metrics['confusion_matrix'] = cm.tolist()
        except:
            pass
    else:
        model = SVR(kernel='rbf')
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'method': 'Support Vector Machine (Regression)',
            'type': 'regression',
            'kernel': 'rbf',
            'train_r2': float(r2_score(y_train, y_train_pred)),
            'test_r2': float(r2_score(y_test, y_test_pred)),
            'train_mse': float(mean_squared_error(y_train, y_train_pred)),
            'test_mse': float(mean_squared_error(y_test, y_test_pred)),
            'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
            'test_mae': float(mean_absolute_error(y_test, y_test_pred)),
            'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        }
    
    return model, metrics, y_test_pred


def perform_prediction(df, input_features, target, method='linear_regression'):
    """
    Main function to perform prediction with specified method
    
    Args:
        df: pandas DataFrame
        input_features: list of input column names
        target: target column name
        method: 'linear_regression', 'logistic_regression', 'decision_tree', 
                'random_forest', or 'svm'
    
    Returns:
        model: trained model
        metrics: evaluation metrics
        predictions: test set predictions
        y_test: actual test values
        is_classification: whether this is a classification task
    """
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler, is_classification = preprocess_prediction_data(
        df, input_features, target
    )
    
    # Perform prediction based on method
    if method == 'linear_regression':
        model, metrics, predictions = linear_regression_model(X_train, X_test, y_train, y_test)
    
    elif method == 'logistic_regression':
        # Force classification for logistic regression
        model, metrics, predictions = logistic_regression_model(X_train, X_test, y_train, y_test)
    
    elif method == 'decision_tree':
        model, metrics, predictions = decision_tree_model(X_train, X_test, y_train, y_test, is_classification)
    
    elif method == 'random_forest':
        model, metrics, predictions = random_forest_model(X_train, X_test, y_train, y_test, is_classification)
    
    elif method == 'svm':
        model, metrics, predictions = svm_model(X_train, X_test, y_train, y_test, is_classification)
    
    else:
        raise ValueError(f"Unknown prediction method: {method}")
    
    # Add data split info
    metrics['train_size'] = len(X_train)
    metrics['test_size'] = len(X_test)
    metrics['n_features'] = len(input_features)
    
    return model, metrics, predictions, y_test, is_classification, scaler


def make_single_prediction(model, scaler, input_values):
    """
    Make a prediction for a single input
    
    Args:
        model: trained model
        scaler: fitted StandardScaler
        input_values: list or array of input values
    
    Returns:
        prediction: predicted value
    """
    # Scale input
    input_scaled = scaler.transform(np.array([input_values]))
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    return float(prediction)


def get_model_interpretation(metrics, input_features):
    """
    Generate human-readable interpretation of model performance
    
    Args:
        metrics: model metrics dict
        input_features: list of feature names
    
    Returns:
        interpretation: dict with interpretations
    """
    interpretation = {
        'method': metrics['method'],
        'type': metrics['type']
    }
    
    if metrics['type'] == 'regression':
        # Regression interpretation
        test_r2 = metrics['test_r2']
        
        if test_r2 >= 0.9:
            interpretation['performance'] = 'Excellent'
            interpretation['quality'] = '✅'
        elif test_r2 >= 0.7:
            interpretation['performance'] = 'Good'
            interpretation['quality'] = '✅'
        elif test_r2 >= 0.5:
            interpretation['performance'] = 'Fair'
            interpretation['quality'] = '⚠️'
        else:
            interpretation['performance'] = 'Poor'
            interpretation['quality'] = '❌'
        
        interpretation['explanation'] = f"Model explains {test_r2*100:.1f}% of variance in test data"
        interpretation['rmse'] = f"Average prediction error: {metrics['test_rmse']:.2f}"
        
    else:
        # Classification interpretation
        test_accuracy = metrics['test_accuracy']
        
        if test_accuracy >= 0.9:
            interpretation['performance'] = 'Excellent'
            interpretation['quality'] = '✅'
        elif test_accuracy >= 0.8:
            interpretation['performance'] = 'Good'
            interpretation['quality'] = '✅'
        elif test_accuracy >= 0.7:
            interpretation['performance'] = 'Fair'
            interpretation['quality'] = '⚠️'
        else:
            interpretation['performance'] = 'Poor'
            interpretation['quality'] = '❌'
        
        interpretation['explanation'] = f"Model correctly classifies {test_accuracy*100:.1f}% of test data"
        interpretation['f1_score'] = f"F1 Score: {metrics['test_f1']:.3f}"
    
    # Feature importance if available
    if 'feature_importance' in metrics and len(input_features) > 0:
        importance_pairs = list(zip(input_features, metrics['feature_importance']))
        importance_pairs.sort(key=lambda x: x[1], reverse=True)
        interpretation['most_important_feature'] = importance_pairs[0][0]
        interpretation['feature_ranking'] = [f[0] for f in importance_pairs]
    
    return interpretation


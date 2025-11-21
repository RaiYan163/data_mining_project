from flask import Flask, request, render_template_string, jsonify, send_from_directory
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter errors
import matplotlib.pyplot as plt
import os
from csv_parser import parse_csv

app = Flask(__name__, static_folder='static')

# Create static directory if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')

# ---------- PRE-GENERATE PLACEHOLDER DASHBOARD CHARTS ----------
def generate_placeholder_plots():
    import numpy as np
    
    # Prediction Placeholder
    plt.figure(figsize=(5,4))
    x = np.linspace(0, 10, 50)
    y_actual = 2 * x + 1 + np.random.randn(50) * 2
    y_pred = 2 * x + 1
    plt.scatter(x, y_actual, alpha=0.6, label='Actual')
    plt.plot(x, y_pred, 'r-', label='Predicted', linewidth=2)
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.title("Prediction Model - Placeholder")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("static/prediction_placeholder.png", dpi=100, bbox_inches='tight')
    plt.close()

    # Clustering Placeholder
    plt.figure(figsize=(5,4))
    np.random.seed(42)
    cluster1 = np.random.randn(30, 2) + [2, 2]
    cluster2 = np.random.randn(30, 2) + [6, 6]
    cluster3 = np.random.randn(30, 2) + [2, 6]
    plt.scatter(cluster1[:, 0], cluster1[:, 1], c='#e74c3c', label='Cluster 1', alpha=0.7, s=60)
    plt.scatter(cluster2[:, 0], cluster2[:, 1], c='#3498db', label='Cluster 2', alpha=0.7, s=60)
    plt.scatter(cluster3[:, 0], cluster3[:, 1], c='#2ecc71', label='Cluster 3', alpha=0.7, s=60)
    plt.xlabel('Feature 1', fontsize=10)
    plt.ylabel('Feature 2', fontsize=10)
    plt.title("Clustering Analysis - Placeholder", fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("static/clustering_placeholder.png", dpi=100, bbox_inches='tight')
    plt.close()

    # Decision Tree Placeholder
    plt.figure(figsize=(5,4))
    # Simple tree structure visualization
    plt.text(0.5, 0.9, 'Root Node\n(Feature X)', ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='#3498db', edgecolor='#2c3e50', linewidth=2))
    plt.text(0.25, 0.6, 'Left Branch\n(X ≤ threshold)', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#2ecc71', edgecolor='#27ae60', linewidth=1.5))
    plt.text(0.75, 0.6, 'Right Branch\n(X > threshold)', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#e74c3c', edgecolor='#c0392b', linewidth=1.5))
    plt.text(0.15, 0.3, 'Leaf 1\nClass A', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#f39c12', edgecolor='#d68910', linewidth=1))
    plt.text(0.35, 0.3, 'Leaf 2\nClass B', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#f39c12', edgecolor='#d68910', linewidth=1))
    plt.text(0.65, 0.3, 'Leaf 3\nClass A', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#f39c12', edgecolor='#d68910', linewidth=1))
    plt.text(0.85, 0.3, 'Leaf 4\nClass C', ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='#f39c12', edgecolor='#d68910', linewidth=1))
    # Draw connecting lines
    plt.plot([0.5, 0.25], [0.85, 0.65], 'k-', linewidth=2, alpha=0.6)
    plt.plot([0.5, 0.75], [0.85, 0.65], 'k-', linewidth=2, alpha=0.6)
    plt.plot([0.25, 0.15], [0.55, 0.35], 'k-', linewidth=1.5, alpha=0.6)
    plt.plot([0.25, 0.35], [0.55, 0.35], 'k-', linewidth=1.5, alpha=0.6)
    plt.plot([0.75, 0.65], [0.55, 0.35], 'k-', linewidth=1.5, alpha=0.6)
    plt.plot([0.75, 0.85], [0.55, 0.35], 'k-', linewidth=1.5, alpha=0.6)
    plt.xlim(0, 1)
    plt.ylim(0.2, 1)
    plt.axis('off')
    plt.title("Decision Tree - Placeholder", pad=20, fontsize=12, fontweight='bold')
    plt.savefig("static/tree_placeholder.png", dpi=100, bbox_inches='tight')
    plt.close()

generate_placeholder_plots()

# Load HTML template
with open("index.html", "r", encoding="utf-8") as f:
    index_html = f.read()


@app.route("/")
def home():
    return render_template_string(index_html)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("csv_file")

    if not file:
        return jsonify({"status": "error", "message": "No CSV uploaded"}), 400

    df = parse_csv(file)
    if df is None:
        return jsonify({"status": "error", "message": "Invalid CSV file"}), 400

    # Get operation details from request
    import json
    operation = request.form.get("operation", "")
    method = request.form.get("method", "")
    input_features_str = request.form.get("input_features", "[]")
    target = request.form.get("target", "")
    
    try:
        input_features = json.loads(input_features_str) if input_features_str else []
    except:
        input_features = []
    
    # Generate visualization based on operation type
    if operation == "prediction":
        plot_path = generate_prediction_plot(df, input_features, target, method)
    elif operation == "clustering":
        plot_path = generate_clustering_plot(df, input_features, method)
    else:
        # Default data preview
        plot_path = generate_data_preview(df)

    return jsonify({
        "status": "success",
        "message": f"CSV processed: {len(df)} rows, {len(df.columns)} columns",
        "plot": plot_path
    })


@app.route("/train", methods=["POST"])
def train():
    """Handle model training request"""
    file = request.files.get("csv_file")
    
    if not file:
        return jsonify({"status": "error", "message": "No CSV uploaded"}), 400
    
    df = parse_csv(file)
    if df is None:
        return jsonify({"status": "error", "message": "Invalid CSV file"}), 400
    
    import json
    method = request.form.get("method", "")
    input_features_str = request.form.get("input_features", "[]")
    target = request.form.get("target", "")
    
    try:
        input_features = json.loads(input_features_str) if input_features_str else []
    except:
        return jsonify({"status": "error", "message": "Invalid input format"}), 400
    
    # Validate inputs
    if len(input_features) == 0:
        return jsonify({"status": "error", "message": "No input features selected"}), 400
    
    if target not in df.columns:
        return jsonify({"status": "error", "message": "Target variable not found in CSV"}), 400
    
    # Train model using actual data
    import numpy as np
    from sklearn.linear_model import LinearRegression
    
    try:
        # Prepare training data
        X = df[input_features].values
        y = df[target].values
        
        # Remove NaN rows
        mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            return jsonify({"status": "error", "message": "No valid data for training"}), 400
        
        # Train model
        model = LinearRegression()
        model.fit(X, y)
        
        # Calculate training metrics
        y_pred = model.predict(X)
        r2_score = model.score(X, y)
        
        # Store model (in a real app, you'd save this to disk or cache)
        # For now, we'll just return success
        
        return jsonify({
            "status": "success",
            "message": f"Model trained on {len(X)} samples",
            "r2_score": float(r2_score),
            "features": input_features,
            "target": target
        })
    except Exception as e:
        return jsonify({"status": "error", "message": f"Training failed: {str(e)}"}), 400


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction request with input values"""
    file = request.files.get("csv_file")
    
    if not file:
        return jsonify({"status": "error", "message": "No CSV uploaded"}), 400
    
    df = parse_csv(file)
    if df is None:
        return jsonify({"status": "error", "message": "Invalid CSV file"}), 400
    
    import json
    method = request.form.get("method", "")
    input_features_str = request.form.get("input_features", "[]")
    target = request.form.get("target", "")
    input_values_str = request.form.get("input_values", "[]")
    
    try:
        input_features = json.loads(input_features_str) if input_features_str else []
        input_values = json.loads(input_values_str) if input_values_str else []
    except:
        return jsonify({"status": "error", "message": "Invalid input format"}), 400
    
    # Validate inputs
    if len(input_features) != len(input_values):
        return jsonify({"status": "error", "message": "Input features and values count mismatch"}), 400
    
    if target not in df.columns:
        return jsonify({"status": "error", "message": "Target variable not found in CSV"}), 400
    
    # Make prediction using trained model
    import numpy as np
    from sklearn.linear_model import LinearRegression
    
    try:
        # Prepare training data (re-train for now, in production you'd load saved model)
        X = df[input_features].values
        y = df[target].values
        
        # Remove NaN rows
        mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            return jsonify({"status": "error", "message": "No valid data for prediction"}), 400
        
        # Train model (in production, load from cache/session)
        model = LinearRegression()
        model.fit(X, y)
        
        # Make prediction
        prediction_input = np.array([input_values]).reshape(1, -1)
        prediction = model.predict(prediction_input)[0]
        
        # Generate updated plot with prediction point
        plot_path = generate_prediction_plot_with_point(df, input_features, target, method, input_values, prediction)
        
        return jsonify({
            "status": "success",
            "prediction": float(prediction),
            "plot_path": plot_path
        })
    except Exception as e:
        return jsonify({"status": "error", "message": f"Prediction failed: {str(e)}"}), 400


def generate_prediction_plot_with_point(df, input_features, target, method, input_values, predicted_value):
    """Generate prediction plot with actual data (blue) and prediction point (red)"""
    import numpy as np
    
    num_features = len(input_features)
    
    # Validate features exist
    missing_features = [f for f in input_features if f not in df.columns]
    if missing_features or target not in df.columns:
        return generate_data_preview(df)
    
    if num_features == 1:
        plt.figure(figsize=(7, 5))
        feature = input_features[0]
        x = df[feature].dropna().values
        y = df[target].dropna().values
        
        mask = ~(pd.isna(x) | pd.isna(y))
        x = x[mask]
        y = y[mask]
        
        if len(x) > 0:
            # Actual data in blue
            plt.scatter(x, y, alpha=0.6, label='Actual Data', color='#3498db', s=50)
            
            # Prediction point in red (circle)
            plt.scatter([input_values[0]], [predicted_value], 
                       color='#e74c3c', s=150, marker='o', 
                       label='Prediction', edgecolors='black', linewidths=2, zorder=5)
            
            # Linear trend
            if len(x) > 1:
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                x_sorted = np.sort(x)
                plt.plot(x_sorted, p(x_sorted), "r--", linewidth=2, label='Trend Line', alpha=0.5)
        
        plt.xlabel(feature)
        plt.ylabel(target)
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n{feature} vs {target}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
    elif num_features == 2:
        # Two features: 3D scatter plot (X = Input1, Y = Input2, Z = Output)
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        
        x = df[input_features[0]].values
        y = df[input_features[1]].values
        z = df[target].values
        
        mask = ~(pd.isna(x) | pd.isna(y) | pd.isna(z))
        x = x[mask]
        y = y[mask]
        z = z[mask]
        
        if len(x) > 0:
            # Actual data in blue
            scatter = ax.scatter(x, y, z, c='#3498db', alpha=0.7, s=50, label='Actual Data')
            
            # Prediction point in red (circle)
            predicted_z = predicted_value
            ax.scatter([input_values[0]], [input_values[1]], [predicted_z],
                      c='#e74c3c', s=300, marker='o',
                      edgecolors='black', linewidths=2, zorder=5, label='Prediction', alpha=0.9)
            
            ax.set_xlabel(input_features[0])
            ax.set_ylabel(input_features[1])
            ax.set_zlabel(target)
            ax.legend()
        
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n3D: {input_features[0]} vs {input_features[1]} vs {target}")
        
    elif num_features == 3:
        # Three features: 2D plot with first input on X, output on Y, second input as color
        plt.figure(figsize=(7, 5))
        x = df[input_features[0]].values
        y = df[target].values  # Output on Y-axis
        z = df[input_features[1]].values  # Second input as color
        # Third input (input_features[2]) is used in model but not visualized
        
        mask = ~(pd.isna(x) | pd.isna(y) | pd.isna(z))
        x = x[mask]
        y = y[mask]
        z = z[mask]
        
        if len(x) > 0:
            # Actual data in blue
            scatter = plt.scatter(x, y, c=z, cmap='Blues', alpha=0.7, s=60, label='Actual Data')
            plt.colorbar(scatter, label=input_features[1])
            
            # Prediction point in red (circle)
            # Note: We only show input[0] on X and output on Y, input[1] affects color
            predicted_y = predicted_value
            plt.scatter([input_values[0]], [predicted_y], 
                       c='#e74c3c', s=200, marker='o',
                       edgecolors='black', linewidths=2, zorder=5, label='Prediction', alpha=0.9)
            
            plt.xlabel(f"{input_features[0]} (X-axis)")
            plt.ylabel(f"{target} (Y-axis)")
            plt.legend()
        
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n{input_features[0]} vs {target}\n(Color = {input_features[1]}, {input_features[2]} used in model)")
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


def generate_data_preview(df):
    """Generate a simple data preview plot"""
    plt.figure(figsize=(6,4))
    try:
        if len(df.columns) >= 2:
            plt.scatter(df.iloc[:, 0], df.iloc[:, 1], alpha=0.6)
            plt.xlabel(df.columns[0])
            plt.ylabel(df.columns[1])
            plt.title("Data Preview: First Two Columns")
        else:
            df.iloc[:,0].plot(kind="line")
            plt.title("Data Preview")
    except:
        plt.plot([1,2,3,4,5], [3,4,1,5,2])
        plt.title("Data Preview (Sample)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


def generate_prediction_plot(df, input_features, target, method):
    """Generate prediction visualization using actual CSV data"""
    import numpy as np
    
    num_features = len(input_features)
    
    # Validate that all features and target exist in dataframe
    missing_features = [f for f in input_features if f not in df.columns]
    if missing_features:
        return generate_data_preview(df)  # Fallback if features don't exist
    
    if target not in df.columns:
        return generate_data_preview(df)  # Fallback if target doesn't exist
    
    # Use actual data from CSV
    if num_features == 1:
        # Single feature: Simple regression line plot using actual data
        plt.figure(figsize=(7, 5))
        feature = input_features[0]
        x = df[feature].dropna().values
        y = df[target].dropna().values
        
        # Align data (remove rows where either is NaN)
        mask = ~(pd.isna(x) | pd.isna(y))
        x = x[mask]
        y = y[mask]
        
        if len(x) > 0:
            plt.scatter(x, y, alpha=0.6, label='Actual Data', color='#3498db', s=50)
            # Simple linear fit for visualization
            if len(x) > 1:
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                x_sorted = np.sort(x)
                plt.plot(x_sorted, p(x_sorted), "g--", linewidth=2, label='Trend Line', alpha=0.5)
        
        plt.xlabel(feature)
        plt.ylabel(target)
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n{feature} vs {target}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
    elif num_features == 2:
        # Two features: 3D scatter plot (X = Input1, Y = Input2, Z = Output)
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        
        x = df[input_features[0]].values
        y = df[input_features[1]].values
        z = df[target].values
        
        # Remove NaN values
        mask = ~(pd.isna(x) | pd.isna(y) | pd.isna(z))
        x = x[mask]
        y = y[mask]
        z = z[mask]
        
        if len(x) > 0:
            # Actual data in blue
            scatter = ax.scatter(x, y, z, c='#3498db', alpha=0.7, s=50, label='Actual Data')
            ax.set_xlabel(input_features[0])
            ax.set_ylabel(input_features[1])
            ax.set_zlabel(target)
            ax.legend()
        
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n3D: {input_features[0]} vs {input_features[1]} vs {target}")
        
    elif num_features == 3:
        # Three features: Show 2D projection with first 2 inputs, output on Y-axis
        # This is clearer than trying to show 4D (3 inputs + 1 output)
        plt.figure(figsize=(7, 5))
        x = df[input_features[0]].values
        y = df[target].values  # Output on Y-axis
        z = df[input_features[1]].values  # Second input as color
        w = df[input_features[2]].values  # Third input - we'll show in subtitle
        
        # Remove NaN values
        mask = ~(pd.isna(x) | pd.isna(y) | pd.isna(z) | pd.isna(w))
        x = x[mask]
        y = y[mask]
        z = z[mask]
        w = w[mask]
        
        if len(x) > 0:
            # X-axis: First input, Y-axis: Output, Color: Second input
            scatter = plt.scatter(x, y, c=z, cmap='Blues', alpha=0.7, s=60)
            plt.colorbar(scatter, label=input_features[1])
            plt.xlabel(f"{input_features[0]} (X-axis)")
            plt.ylabel(f"{target} (Y-axis)")
        
        plt.title(f"Prediction: {method.replace('_', ' ').title()}\n{input_features[0]} vs {target}\n(Color = {input_features[1]}, {input_features[2]} not shown in 2D)")
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


def generate_clustering_plot(df, input_features, method):
    """Generate clustering visualization (always 2D for 2 features)"""
    import numpy as np
    
    plt.figure(figsize=(7, 5))
    
    if len(input_features) == 2 and all(f in df.columns for f in input_features):
        x = df[input_features[0]].values
        y = df[input_features[1]].values
        # Simulate clusters
        n = len(x)
        clusters = np.random.randint(0, 3, n)
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        for i in range(3):
            mask = clusters == i
            plt.scatter(x[mask], y[mask], c=colors[i], label=f'Cluster {i+1}', alpha=0.7, s=60)
        plt.xlabel(input_features[0])
        plt.ylabel(input_features[1])
    else:
        # Placeholder
        np.random.seed(42)
        cluster1 = np.random.randn(30, 2) + [2, 2]
        cluster2 = np.random.randn(30, 2) + [6, 6]
        cluster3 = np.random.randn(30, 2) + [2, 6]
        plt.scatter(cluster1[:, 0], cluster1[:, 1], c='#e74c3c', label='Cluster 1', alpha=0.7, s=60)
        plt.scatter(cluster2[:, 0], cluster2[:, 1], c='#3498db', label='Cluster 2', alpha=0.7, s=60)
        plt.scatter(cluster3[:, 0], cluster3[:, 1], c='#2ecc71', label='Cluster 3', alpha=0.7, s=60)
        plt.xlabel(input_features[0] if len(input_features) > 0 else 'Feature 1')
        plt.ylabel(input_features[1] if len(input_features) > 1 else 'Feature 2')
    
    plt.title(f"Clustering: {method.replace('_', ' ').title()}\n2D Cluster Visualization")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


if __name__ == "__main__":
    app.run(debug=True)

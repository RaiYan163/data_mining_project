from flask import Flask, request, render_template_string, jsonify, send_from_directory
import pandas as pd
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

    # Simple placeholder plot for uploaded CSV - Data Preview
    plt.figure(figsize=(6,4))
    try:
        # Show basic data distribution
        if len(df.columns) >= 2:
            plt.scatter(df.iloc[:, 0], df.iloc[:, 1], alpha=0.6)
            plt.xlabel(df.columns[0])
            plt.ylabel(df.columns[1])
            plt.title("Data Preview: First Two Columns")
        else:
            df.iloc[:,0].plot(kind="line")
            plt.title("Data Preview")
    except:
        plt.plot([1,2,3,4,5], [3,4,1,5,2])  # fallback
        plt.title("Data Preview (Sample)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()

    return jsonify({
        "status": "success",
        "message": f"CSV processed: {len(df)} rows, {len(df.columns)} columns",
        "plot": "/static/uploaded_plot.png"
    })


if __name__ == "__main__":
    app.run(debug=True)

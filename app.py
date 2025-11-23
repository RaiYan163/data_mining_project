from flask import Flask, request, render_template_string, jsonify, send_from_directory, render_template
from itertools import combinations
import csv
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter errors
import matplotlib.pyplot as plt
import os
from csv_parser import parse_csv
from clustering import perform_clustering, generate_cluster_summary
from prediction import perform_prediction, make_single_prediction, get_model_interpretation
from gemini_analyzer import analyze_clustering_with_gemini, analyze_prediction_with_gemini, format_analysis_for_frontend
import networkx as nx
from collections import defaultdict

app = Flask(__name__, static_folder='static')

# Create static directory if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')

# Global storage for trained models (in production, use Redis or database)
trained_models = {}

def load_transactions_from_parsed_csv(df):
    # parse_csv returns a DataFrame
    # df = parse_csv(path)

    # Make sure there is a column named "Items"
    if "Items" not in df.columns:
        raise ValueError("CSV must have an 'Items' column")

    transactions = []

    for items_str in df["Items"]:
        # split space-separated items into a list
        items = str(items_str).split()
        transactions.append(items)
    
    print(transactions)
    return transactions

def load_transactions_from_csv(rows):
    return load_transactions_from_parsed_csv(rows)

    print(type(rows))

    header = rows[0]
    tid_index = header.index('TID')
    items_index = header.index("Items")

    transactions = []

    for row in rows[1:]:
        raw_items = row[items_index]

        items = raw_items.split()
        transactions.append(items)
    print(transactions)
    return transactions

def generate_candidates(freq_sets, k):
    candidates = []
    freq_list = list(freq_sets)
    for i in range(len(freq_list)):
        for j in range(i+1, len(freq_list)):
            L1 = sorted(list(freq_list[i]))
            L2 = sorted(list(freq_list[j]))
            if L1[:k-2] == L2[:k-2]:
                candidates.append(frozenset(set(L1) | set(L2)))
    return candidates

def filter_candidates(T, candidates, minsup):
    total = len(T)
    freq_sets = {}
    for c in candidates:
        count = sum(1 for t in T if c.issubset(t))
        support = count / total
        if support >= minsup:
            freq_sets[c] = support
    return freq_sets

def apriori2(transactions, minsup = 0.1):
    T = list(map(set, transactions))
    items = {i for t in T for i in t}
    print(items)
    C1 = [frozenset([i]) for i in items]
    print(C1)
    L1 = filter_candidates(T, C1, minsup)
    print(L1)

    freq_itemsets = dict(L1)
    print(freq_itemsets)
    Lk = L1
    k = 2

    while Lk:
        print(f'k = {k}')
        Ck = generate_candidates(Lk.keys(), k)
        Lk = filter_candidates(T, Ck, minsup)
        print(f'Ck = {Ck}')
        print(f'Lk = {Lk}')
        freq_itemsets.update(Lk)
        k += 1
    
    print(freq_itemsets)
    return freq_itemsets

def generate_rules(freq_itemsets, minconf = 0.5, output_path = '/static/apriori.png'):
    G = nx.DiGraph()
    level_nodes = defaultdict(list)

    rules = []
    max_itemset = None
    max_len = -1
    for itemset, support in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        if len(itemset) > max_len:
            max_itemset = itemset
            max_len = len(itemset)
    
    level_nodes = defaultdict(list)
    root_label = f'{",".join(max_itemset)} => {",".join(frozenset([]))}'

    level_nodes[0].append(root_label)
    G.add_node(root_label, level = 0)

    st = []
    st.append((max_itemset, frozenset([])))
    nodes = set()
    while len(st) > 0:
        antecedent, consequent = st.pop()
        node_label0 = f"{','.join(antecedent)} => {','.join(consequent)}"
        # if len(consequent) == 0:
            # node_label += 

        for a in combinations(antecedent, 1):
            new_ante = antecedent - frozenset(a)
            new_conseq = consequent | frozenset(a)
            entire = antecedent | consequent

            supp_a = 0
            supp_tot = 0

            for i in list(freq_itemsets.keys()):
                if new_ante <= i:
                    supp_a += 1
                if entire <= i:
                    supp_tot += 1

            supp_a /= len(list(freq_itemsets.keys()))
            supp_tot /= len(list(freq_itemsets.keys()))
            
            if supp_a == 0:
                supp_a = 1e-9

            conf = supp_tot / supp_a

            if conf >= minconf:
                # Need to add this to graph.
                node_label = f"{','.join(new_ante)} => {','.join(new_conseq)}"
                
                level = len(new_conseq)
                if node_label in level_nodes[level]:
                    pass
                else:
                    level_nodes[level].append(node_label)
                G.add_node(node_label, level=level)
                G.add_edge(node_label0, node_label)
                st.append((new_ante, new_conseq))
             
    pos = {}
    y_gap = 1.5
    xs = []
    for level, nodes in level_nodes.items():
        x_gap = 3
        for i, node in enumerate(nodes):
            pos[node] = (i * x_gap, -level * y_gap)
            xs.append(i * x_gap)
            print(f'node: {node}, pos: {pos[node]}')
    xs = sorted(xs)
    n_xs = len(xs)

    center_x = None
    if n_xs % 2 == 1:
        center_x = xs[n_xs // 2]
    else:
        center_x = (xs[n_xs // 2] + xs[n_xs // 2 + 1])/2

    pos[root_label] = (center_x, 0)

       
    plt.figure(figsize=(14, 8))
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color="lightblue")
    nx.draw_networkx_labels(G, pos, font_size=10)
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=20)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_apriori_lattice(rules, output_path):
    """
    Generates a lattice visualization of Apriori rules.
    Each node = rule (antecedent => consequent)
    Levels = size of antecedent
    Edges = from smaller antecedent rules to larger ones that contain them
    """
    G = nx.DiGraph()
    level_nodes = defaultdict(list)

    # Add nodes and group by level = size of antecedent
    for antecedent, consequent, conf in rules:
        node_label = f"{','.join(antecedent)} => {','.join(consequent)}\n({conf:.2f})"
        level = len(antecedent)
        level_nodes[level].append(node_label)
        G.add_node(node_label, level=level)

    # Add edges: connect rule to rules with larger antecedent containing it
    for level in sorted(level_nodes.keys()):
        for node in level_nodes[level]:
            ant_items = set(node.split(" => ")[0].split(","))
            for next_level in range(level+1, max(level_nodes.keys())+1):
                for higher_node in level_nodes[next_level]:
                    higher_ant = set(higher_node.split(" => ")[0].split(","))
                    if ant_items.issubset(higher_ant):
                        G.add_edge(node, higher_node)

    # Position nodes by level
    pos = {}
    y_gap = 1.5
    for level, nodes in level_nodes.items():
        x_gap = 3
        for i, node in enumerate(nodes):
            pos[node] = (i * x_gap, -level * y_gap)

    # Draw graph
    plt.figure(figsize=(14, 8))
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color="lightblue")
    nx.draw_networkx_labels(G, pos, font_size=10)
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=20)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
def generate_graph_png(rules, output_path):
    generate_apriori_lattice(rules, output_path)
    return;
    G = nx.DiGraph()

    # Add edges
    for antecedent, consequent, conf in rules:
        for a in antecedent:
            for c in consequent:
                G.add_edge(a, c, weight=conf)

    plt.figure(figsize=(10, 6))
    pos = nx.spring_layout(G, seed=42)

    # Draw nodes & edges
    nx.draw_networkx_nodes(G, pos, node_size=1000, node_color="lightblue")
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=20)
    nx.draw_networkx_labels(G, pos, font_size=10)

    # Edge labels = confidence
    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(output_path)
    plt.close()

def generate_lattice_png(rules, output_path):
    """
    Generates a lattice of frequent itemsets based on rules.
    Nodes = itemsets
    Edges = rules (antecedent -> antecedent ∪ consequent) with confidence labels
    """
    G = nx.DiGraph()

    # Add nodes for all itemsets appearing in rules
    for antecedent, consequent, conf in rules:
        ant_set = frozenset(antecedent)
        cons_set = frozenset(consequent)
        full_set = ant_set | cons_set

        # Node labels as comma-separated items
        G.add_node(ant_set, label=",".join(antecedent))
        G.add_node(full_set, label=",".join(list(full_set)))

        # Edge = rule from antecedent to full itemset
        G.add_edge(ant_set, full_set, weight=conf)

    # Use graphviz layout for hierarchical appearance
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except:
        # fallback to spring layout if pygraphviz not installed
        pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(12, 8))

    # Draw nodes with labels
    labels = nx.get_node_attributes(G, 'label')
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color="lightblue")
    nx.draw_networkx_labels(G, pos, labels, font_size=10)

    # Draw edges
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=20)

    # Draw edge labels = confidence
    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

"""
d'ef generate_rule_lattice_png(rules, output_path):
    G = nx.DiGraph()

    # Each node = full rule string
    for antecedent, consequent, conf in rules:
        node_label = f"{','.join(antecedent)} => {','.join(consequent)}\n({conf:.2f})"
        G.add_node(node_label)

    # Optional: connect nodes if you want subset relationships
    # For simplicity, here we just visualize all nodes without edges
    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(12, 8))
    nx.draw_networkx_nodes(G, pos, node_size=1500, node_color="lightgreen")
    nx.draw_networkx_labels(G, pos, font_size=10)
    nx.draw_networkx_edges(G, pos, arrows=True)  # only if you added edges
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
"""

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


def apriori(df):
    transactions = load_transactions_from_csv(df)
    freq = apriori2(transactions, minsup = 0.2)
    print(type(freq))
    print(list(freq.keys()))
    print(type(list(freq.keys())[0]))
    output_file = os.path.join('static', 'apriori.png')
    rules = generate_rules(freq, minconf = 0.1, output_path = output_file)

    return output_file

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
    
    # Debug logging to verify method parameter
    print(f"📥 Backend received: operation={operation}, method={method}, features={input_features_str}")
    
    try:
        input_features = json.loads(input_features_str) if input_features_str else []
    except:
        input_features = []
    
    # Generate visualization based on operation type
    if operation == "prediction":
        plot_path = generate_prediction_plot(df, input_features, target, method)
    elif operation == "clustering":
        plot_path = generate_clustering_plot(df, input_features, method)
    elif operation == 'apriori':
        plot_path = apriori(df)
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
    """Handle model training request using prediction module"""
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
    
    try:
        # Train model using prediction module
        model, metrics, predictions, y_test, is_classification, scaler = perform_prediction(
            df, input_features, target, method=method
        )
        
        # Store model, scaler, metrics, and metadata for later use
        model_key = f"{method}_{target}_{'_'.join(input_features)}"
        trained_models[model_key] = {
            'model': model,
            'scaler': scaler,
            'metrics': metrics,
            'input_features': input_features,
            'target': target,
            'method': method,
            'is_classification': is_classification
        }
        
        # Get interpretation
        interpretation = get_model_interpretation(metrics, input_features)
        
        # Build response
        response = {
            "status": "success",
            "message": f"Model trained successfully using {metrics['method']}",
            "metrics": metrics,
            "interpretation": interpretation,
            "model_key": model_key
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"status": "error", "message": f"Training failed: {str(e)}"}), 400


@app.route("/analyze", methods=["POST"])
def analyze():
    """Handle clustering analysis request"""
    file = request.files.get("csv_file")
    
    if not file:
        return jsonify({"status": "error", "message": "No CSV uploaded"}), 400
    
    df = parse_csv(file)
    if df is None:
        return jsonify({"status": "error", "message": "Invalid CSV file"}), 400
    
    import json
    method = request.form.get("method", "")
    input_features_str = request.form.get("input_features", "[]")
    
    try:
        input_features = json.loads(input_features_str) if input_features_str else []
    except:
        return jsonify({"status": "error", "message": "Invalid input format"}), 400
    
    # Validate inputs
    if len(input_features) != 2:
        return jsonify({"status": "error", "message": "Clustering requires exactly 2 features"}), 400
    
    try:
        # Perform clustering analysis
        labels, X_original, metrics, model = perform_clustering(
            df, 
            input_features, 
            method=method,
            n_clusters=3
        )
        
        # Generate cluster summary
        summary = generate_cluster_summary(df, input_features, labels)
        
        # Get AI-powered analysis from Gemini
        gemini_analysis = analyze_clustering_with_gemini(
            method=method,
            features=input_features,
            metrics=metrics,
            summary=summary,
            n_samples=len(labels)
        )
        
        # Format for frontend display
        formatted_analysis = format_analysis_for_frontend(gemini_analysis)
        
        # Build analysis response
        analysis = {
            "status": "success",
            "method": method,
            "features": input_features,
            "metrics": metrics,
            "summary": summary,
            "n_clusters": metrics.get('n_clusters', 0),
            "n_samples": len(labels),
            "ai_analysis": formatted_analysis,
            "ai_analysis_raw": gemini_analysis
        }
        
        return jsonify(analysis)
        
    except Exception as e:
        return jsonify({"status": "error", "message": f"Analysis failed: {str(e)}"}), 400


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction request with input values using trained model"""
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
    
    # Get stored model
    model_key = f"{method}_{target}_{'_'.join(input_features)}"
    
    if model_key not in trained_models:
        return jsonify({"status": "error", "message": "Model not trained yet. Please train first."}), 400
    
    try:
        model_data = trained_models[model_key]
        model = model_data['model']
        scaler = model_data['scaler']
        
        # Make prediction using stored model
        prediction = make_single_prediction(model, scaler, input_values)
        
        # For visualization, we need to load the CSV again
        file = request.files.get("csv_file")
        if file:
            df = parse_csv(file)
            if df is not None:
                # Generate updated plot with prediction point
                plot_path = generate_prediction_plot_with_point(
                    df, input_features, target, method, input_values, prediction
                )
            else:
                plot_path = None
        else:
            plot_path = None
        
        return jsonify({
            "status": "success",
            "prediction": float(prediction),
            "plot_path": plot_path,
            "is_classification": model_data['is_classification']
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
    """Generate prediction visualization - shows data and trained model if available"""
    import numpy as np
    
    num_features = len(input_features)
    
    # Validate that all features and target exist in dataframe
    missing_features = [f for f in input_features if f not in df.columns]
    if missing_features:
        return generate_data_preview(df)  # Fallback if features don't exist
    
    if target not in df.columns:
        return generate_data_preview(df)  # Fallback if target doesn't exist
    
    # Check if model is already trained
    model_key = f"{method}_{target}_{'_'.join(input_features)}"
    y_pred_full = None
    metrics = None
    
    if model_key in trained_models:
        # Use existing trained model for predictions
        try:
            model_data = trained_models[model_key]
            model = model_data['model']
            scaler = model_data['scaler']
            
            # Get full predictions for all data
            X_full = df[input_features].values
            y_full = df[target].values
            mask = ~(np.isnan(X_full).any(axis=1) | np.isnan(y_full))
            X_full_clean = X_full[mask]
            
            # Scale and predict using stored scaler
            X_full_scaled = scaler.transform(X_full_clean)
            y_pred_full = model.predict(X_full_scaled)
            
            # Get metrics from stored model (if available)
            metrics = model_data.get('metrics', None)
            
        except Exception as e:
            # If prediction fails, just show data
            y_pred_full = None
            metrics = None
    
    # Use actual data from CSV
    if num_features == 1:
        # Single feature: Regression/classification plot with model predictions
        plt.figure(figsize=(7, 5))
        feature = input_features[0]
        x = df[feature].values
        y = df[target].values
        
        # Align data (remove rows where either is NaN)
        mask = ~(pd.isna(x) | pd.isna(y))
        x_clean = x[mask]
        y_clean = y[mask]
        
        if len(x_clean) > 0:
            plt.scatter(x_clean, y_clean, alpha=0.6, label='Actual Data', color='#3498db', s=50)
            
            # Plot model predictions if available
            if y_pred_full is not None and len(y_pred_full) == len(x_clean):
                # Sort by x for smooth line
                sort_idx = np.argsort(x_clean)
                plt.plot(x_clean[sort_idx], y_pred_full[sort_idx], 
                        'r-', linewidth=2, label=f'{method.replace("_", " ").title()} Fit', alpha=0.7)
        
        plt.xlabel(feature, fontsize=11, fontweight='bold')
        plt.ylabel(target, fontsize=11, fontweight='bold')
        
        # Build title
        title = f"{method.replace('_', ' ').title()}\n{feature} → {target}"
        
        if metrics:
            # Model is trained - show metrics
            if 'test_r2' in metrics:
                title += f"\nR² = {metrics['test_r2']:.3f}"
            elif 'test_accuracy' in metrics:
                title += f"\nAccuracy = {metrics['test_accuracy']:.3f}"
        else:
            # Model not trained yet
            title += "\n⚠️ Model not trained - Click 'Train Model' button"
        
        plt.title(title, fontsize=12, fontweight='bold')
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
            ax.set_xlabel(input_features[0], fontweight='bold')
            ax.set_ylabel(input_features[1], fontweight='bold')
            ax.set_zlabel(target, fontweight='bold')
            ax.legend()
        
        title = f"{method.replace('_', ' ').title()}\n3D: {input_features[0]} + {input_features[1]} → {target}"
        
        if metrics:
            # Model is trained
            if 'test_r2' in metrics:
                title += f"\nR² = {metrics['test_r2']:.3f}"
            elif 'test_accuracy' in metrics:
                title += f"\nAccuracy = {metrics['test_accuracy']:.3f}"
        else:
            # Model not trained yet
            title += "\n⚠️ Train model first"
        
        plt.title(title, fontsize=12, fontweight='bold')
        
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
            plt.xlabel(f"{input_features[0]}", fontweight='bold')
            plt.ylabel(f"{target}", fontweight='bold')
        
        title = f"{method.replace('_', ' ').title()}\n{input_features[0]} → {target}\n(Color={input_features[1]}, {input_features[2]} in model)"
        
        if metrics:
            # Model is trained
            if 'test_r2' in metrics:
                title += f"\nR² = {metrics['test_r2']:.3f}"
            elif 'test_accuracy' in metrics:
                title += f"\nAcc = {metrics['test_accuracy']:.3f}"
        else:
            # Model not trained yet
            title += "\n⚠️ Train model first"
        
        plt.title(title, fontsize=11, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


def generate_clustering_plot(df, input_features, method):
    """Generate clustering visualization using actual clustering algorithms"""
    import numpy as np
    
    # Debug: Log which method is being used
    print(f"🎨 Generating clustering plot with method: '{method}'")
    
    plt.figure(figsize=(8, 6))
    
    # Validate features
    if len(input_features) != 2:
        plt.text(0.5, 0.5, 'Clustering requires exactly 2 features', 
                ha='center', va='center', fontsize=14, color='red')
        plt.axis('off')
        plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
        plt.close()
        return "/static/uploaded_plot.png"
    
    if not all(f in df.columns for f in input_features):
        plt.text(0.5, 0.5, 'Selected features not found in data', 
                ha='center', va='center', fontsize=14, color='red')
        plt.axis('off')
        plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
        plt.close()
        return "/static/uploaded_plot.png"
    
    try:
        # Perform actual clustering
        labels, X_original, metrics, model = perform_clustering(
            df, 
            input_features, 
            method=method,
            n_clusters=3  # Default to 3 clusters
        )
        
        # Get unique clusters
        unique_labels = sorted(set(labels))
        n_clusters = len([l for l in unique_labels if l != -1])
        
        # Color palette
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', 
                 '#e67e22', '#1abc9c', '#34495e', '#f368e0', '#ff6348']
        
        # Plot each cluster
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                # Noise points (for DBSCAN)
                plt.scatter(X_original[mask, 0], X_original[mask, 1], 
                          c='gray', label='Noise', alpha=0.4, s=30, marker='x')
            else:
                plt.scatter(X_original[mask, 0], X_original[mask, 1], 
                          c=colors[label % len(colors)], 
                          label=f'Cluster {label+1}', 
                          alpha=0.7, s=80, edgecolors='black', linewidths=0.5)
        
        # Add cluster centers for K-Means
        if method == 'kmeans' and hasattr(model, 'cluster_centers_'):
            # Transform centers back to original scale
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            scaler.fit(df[input_features].dropna().values)
            centers = scaler.inverse_transform(model.cluster_centers_)
            plt.scatter(centers[:, 0], centers[:, 1], 
                       c='black', marker='*', s=500, 
                       edgecolors='yellow', linewidths=2,
                       label='Centroids', zorder=10)
        
        plt.xlabel(input_features[0], fontsize=12, fontweight='bold')
        plt.ylabel(input_features[1], fontsize=12, fontweight='bold')
        
        # Title with metrics
        title = f"{method.replace('_', ' ').title()} Clustering\n"
        title += f"{n_clusters} Clusters Found"
        if metrics.get('silhouette_score') is not None:
            title += f" | Silhouette: {metrics['silhouette_score']:.3f}"
        
        plt.title(title, fontsize=13, fontweight='bold', pad=15)
        plt.legend(loc='best', fontsize=9)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
    except Exception as e:
        # Error handling
        plt.text(0.5, 0.5, f'Clustering Error:\n{str(e)}', 
                ha='center', va='center', fontsize=12, color='red',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='red'))
        plt.axis('off')
    
    plt.savefig("static/uploaded_plot.png", dpi=100, bbox_inches='tight')
    plt.close()
    return "/static/uploaded_plot.png"


if __name__ == "__main__":
    app.run(debug=True)

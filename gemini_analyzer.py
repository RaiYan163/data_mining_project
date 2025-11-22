"""
Gemini AI Analyzer for Data Mining Dashboard
Generates AI-powered insights for clustering and prediction results
"""

import os
import google.generativeai as genai
import json

# Suppress ALTS credentials warning (not needed when not running on GCP)
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

# ============================================
# GEMINI API KEY - Paste your API key here
# ============================================
GEMINI_API_KEY = "AIzaSyBh6vxPV6MpYZ8Fe0dgemRj-_T--DdFeSY"
# ============================================

# Configure Gemini with API key
if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        api_key = GEMINI_API_KEY
        
        # Try to get available models to find the correct one
        try:
            available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
            # Prefer flash models (faster and cheaper) - updated with latest available models
            preferred_models = [
                'gemini-2.5-flash',           # Latest stable flash model
                'gemini-2.0-flash-001',        # Stable 2.0 flash
                'gemini-2.0-flash',           # 2.0 flash
                'gemini-1.5-flash-002',       # 1.5 flash stable
                'gemini-1.5-flash',           # 1.5 flash
                'gemini-2.5-pro',             # Latest pro model
                'gemini-1.5-pro-002',         # 1.5 pro stable
                'gemini-1.5-pro'              # 1.5 pro
            ]
            model_name = None
            for pref in preferred_models:
                # Check if model name matches (could be full path like 'models/gemini-2.5-flash')
                for avail in available_models:
                    # Extract short name from full path
                    avail_short = avail.split('/')[-1] if '/' in avail else avail
                    if pref == avail_short:
                        model_name = pref
                        break
                if model_name:
                    break
            
            # If no preferred model found, use first available stable model
            if not model_name and available_models:
                # Extract model name from full path (e.g., 'models/gemini-2.5-flash' -> 'gemini-2.5-flash')
                model_name = available_models[0].split('/')[-1] if '/' in available_models[0] else available_models[0]
            
            GEMINI_MODEL_NAME = model_name or 'gemini-2.5-flash'  # Default fallback
            if GEMINI_MODEL_NAME:
                print(f"Gemini API: Using model '{GEMINI_MODEL_NAME}'")
        except Exception as e:
            print(f"Warning: Could not list available models: {e}")
            GEMINI_MODEL_NAME = 'gemini-2.5-flash'  # Default fallback
            print(f"Gemini API: Using default model '{GEMINI_MODEL_NAME}'")
    except Exception as e:
        print(f"Warning: Could not configure Gemini API key: {e}")
        api_key = None
        GEMINI_MODEL_NAME = None
else:
    api_key = None
    GEMINI_MODEL_NAME = None


def analyze_clustering_with_gemini(method, features, metrics, summary, n_samples):
    """
    Send clustering results to Gemini API for analysis
    
    Args:
        method: clustering method name
        features: list of feature names
        metrics: clustering metrics dict
        summary: cluster summary dict
        n_samples: total number of samples
    
    Returns:
        analysis_text: AI-generated analysis
    """
    if not api_key:
        return "⚠️ Gemini API key not configured. Please set GEMINI_API_KEY variable in gemini_analyzer.py"
    
    try:
        # Prepare data for Gemini
        prompt = f"""You are a data mining expert analyzing clustering results. Provide insights in a clear, professional manner.

**CLUSTERING ANALYSIS REQUEST**

Method: {method}
Features: {', '.join(features)}
Total Samples: {n_samples}

**Metrics:**
"""
        
        if metrics:
            if metrics.get('n_clusters'):
                prompt += f"- Number of Clusters: {metrics['n_clusters']}\n"
            if metrics.get('silhouette_score') is not None:
                prompt += f"- Silhouette Score: {metrics['silhouette_score']:.3f} (Range: -1 to 1, higher is better)\n"
            if metrics.get('davies_bouldin_score') is not None:
                prompt += f"- Davies-Bouldin Index: {metrics['davies_bouldin_score']:.3f} (Lower is better)\n"
            if metrics.get('calinski_harabasz_score') is not None:
                prompt += f"- Calinski-Harabasz Index: {metrics['calinski_harabasz_score']:.2f} (Higher is better)\n"
            if metrics.get('n_noise'):
                prompt += f"- Noise Points: {metrics['n_noise']}\n"
        
        prompt += "\n**Cluster Breakdown:**\n"
        if summary:
            for cluster_name, cluster_data in summary.items():
                prompt += f"\n{cluster_name}:\n"
                prompt += f"  - Size: {cluster_data['count']} samples ({cluster_data['percentage']:.1f}%)\n"
                prompt += f"  - Mean values:\n"
                for feature, mean_val in cluster_data['means'].items():
                    prompt += f"    • {feature}: {mean_val:.2f}\n"
        
        prompt += """

**OUTPUT FORMAT REQUIREMENTS:**

You MUST follow this exact format structure. Use ONLY these section headers and formatting:

### 🌟 Overall Assessment
[Write 2-3 sentences about the quality of clustering and what it reveals about the data. No bullet points here, just paragraph text.]

### 🔍 Cluster Insights
[For each cluster, write 1-2 sentences describing its characteristics. Use this format:]
* **Cluster 0:** [Description of cluster 0]
* **Cluster 1:** [Description of cluster 1]
[Continue for all clusters...]

### ✨ Key Findings
[Write 3-4 bullet points. Each bullet point should be a complete sentence starting with an asterisk:]
* [First important pattern or relationship]
* [Second important finding]
* [Third key insight]
* [Fourth significant observation]

### 💡 Recommendations
[Write 2-3 actionable suggestions. Each recommendation should be a complete sentence starting with an asterisk:]
* [First recommendation]
* [Second recommendation]
* [Third recommendation]

**CRITICAL FORMATTING RULES:**
1. Use EXACTLY the headers shown above (### 🌟 Overall Assessment, ### 🔍 Cluster Insights, etc.)
2. Use asterisk (*) for ALL bullet points, not dashes or other symbols
3. Use **bold** for cluster names and important terms (e.g., **Cluster 0:**)
4. Headers must start with ### followed by emoji and text
5. Do NOT use numbered lists (1., 2., 3.) - use bullet points only
6. Keep paragraphs concise (2-3 sentences max)
7. Do NOT add extra markdown formatting beyond what's specified

Keep the response concise, professional, and actionable.
"""
        
        # Call Gemini API
        if not GEMINI_MODEL_NAME:
            return "⚠️ Gemini API model not available. Please check your API key configuration."
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        response = model.generate_content(prompt)
        
        return response.text
        
    except Exception as e:
        return f"⚠️ Error generating AI analysis: {str(e)}\n\nPlease check your API key and internet connection."


def analyze_prediction_with_gemini(method, features, target, metrics, interpretation):
    """
    Send prediction results to Gemini API for analysis
    
    Args:
        method: prediction method name
        features: list of feature names
        target: target variable name
        metrics: prediction metrics dict
        interpretation: model interpretation dict
    
    Returns:
        analysis_text: AI-generated analysis
    """
    if not api_key:
        return "⚠️ Gemini API key not configured. Please set GEMINI_API_KEY variable in gemini_analyzer.py"
    
    try:
        # Prepare data for Gemini
        model_type = metrics.get('type', 'unknown')
        
        prompt = f"""You are a data mining expert analyzing prediction model results. Provide insights in a clear, professional manner.

**PREDICTION ANALYSIS REQUEST**

Method: {method}
Type: {model_type.upper()}
Features: {', '.join(features)}
Target Variable: {target}

**Performance Metrics:**
"""
        
        if model_type == 'regression':
            prompt += f"""
- Train R² Score: {metrics.get('train_r2', 0):.3f}
- Test R² Score: {metrics.get('test_r2', 0):.3f}
- Test RMSE: {metrics.get('test_rmse', 0):.3f}
- Test MAE: {metrics.get('test_mae', 0):.3f}
"""
        else:  # classification
            prompt += f"""
- Train Accuracy: {metrics.get('train_accuracy', 0):.3f}
- Test Accuracy: {metrics.get('test_accuracy', 0):.3f}
- Precision: {metrics.get('test_precision', 0):.3f}
- Recall: {metrics.get('test_recall', 0):.3f}
- F1 Score: {metrics.get('test_f1', 0):.3f}
"""
        
        prompt += f"""
**Dataset:**
- Training Size: {metrics.get('train_size', 0)} samples
- Test Size: {metrics.get('test_size', 0)} samples
- Number of Features: {metrics.get('n_features', 0)}

**Model Interpretation:**
- Performance: {interpretation.get('performance', 'Unknown')} {interpretation.get('quality', '')}
- Explanation: {interpretation.get('explanation', 'N/A')}
"""
        
        if 'feature_importance' in metrics and len(features) > 0:
            prompt += "\n**Feature Importance:**\n"
            for i, feature in enumerate(features):
                if i < len(metrics['feature_importance']):
                    prompt += f"- {feature}: {metrics['feature_importance'][i]:.3f}\n"
        
        prompt += """

**OUTPUT FORMAT REQUIREMENTS:**

You MUST follow this exact format structure. Use ONLY these section headers and formatting:

### 📊 Model Performance Summary
[Write 2-3 sentences about how well the model is performing, whether it's overfitting or underfitting. No bullet points here, just paragraph text.]

### 🔬 Feature Analysis
[Write 2-3 sentences about which features are most important and what relationships the model captures. No bullet points here, just paragraph text.]

### ✨ Key Insights
[Write 3-4 bullet points. Each bullet point should be a complete sentence starting with an asterisk:]
* [First important finding]
* [Second predictive pattern]
* [Third key insight]
* [Fourth significant observation]

### 💡 Recommendations
[Write 2-3 actionable suggestions. Each recommendation should be a complete sentence starting with an asterisk:]
* [First recommendation for improving the model]
* [Second recommendation for using predictions in practice]
* [Third recommendation for next steps]

**CRITICAL FORMATTING RULES:**
1. Use EXACTLY the headers shown above (### 📊 Model Performance Summary, ### 🔬 Feature Analysis, etc.)
2. Use asterisk (*) for ALL bullet points, not dashes or other symbols
3. Use **bold** for important terms, feature names, or metrics (e.g., **R² Score**, **Feature X**)
4. Headers must start with ### followed by emoji and text
5. Do NOT use numbered lists (1., 2., 3.) - use bullet points only
6. Keep paragraphs concise (2-3 sentences max)
7. Do NOT add extra markdown formatting beyond what's specified

Keep the response concise, professional, and actionable.
"""
        
        # Call Gemini API
        if not GEMINI_MODEL_NAME:
            return "⚠️ Gemini API model not available. Please check your API key configuration."
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        response = model.generate_content(prompt)
        
        return response.text
        
    except Exception as e:
        return f"⚠️ Error generating AI analysis: {str(e)}\n\nPlease check your API key and internet connection."


def format_analysis_for_frontend(analysis_text):
    """
    Format the Gemini response for better display in the frontend
    
    Args:
        analysis_text: raw text from Gemini
    
    Returns:
        formatted HTML string
    """
    import re
    # Convert markdown-style formatting to HTML
    lines = analysis_text.split('\n')
    formatted = []
    in_list = False
    in_sublist = False
    
    for i, line in enumerate(lines):
        original_line = line
        line = line.strip()
        
        # Skip empty lines (but close lists if needed)
        if not line:
            if in_list:
                formatted.append('</ul>')
                in_list = False
            if in_sublist:
                formatted.append('</ul>')
                in_sublist = False
            continue
        
        # Detect headers - prioritize markdown headers since we request that format
        is_header = False
        header_level = 3  # h3 by default
        
        # Markdown headers (### is what we request in prompts)
        if line.startswith('###'):
            is_header = True
            header_level = 3
            line = line.replace('###', '').strip()
        elif line.startswith('##'):
            is_header = True
            header_level = 3
            line = line.replace('##', '').strip()
        elif line.startswith('#'):
            is_header = True
            header_level = 2
            line = line.replace('#', '').strip()
        # Headers with markdown ** (fallback)
        elif line.startswith('**') and line.endswith('**') and len(line) < 100:
            is_header = True
            header_level = 3
            line = line.strip('*')
        # Headers with emojis (fallback for cases where markdown isn't used)
        elif len(line) > 0:
            first_char = line[0]
            # Check if it's an emoji (unicode > 127) or common emoji patterns
            is_emoji_start = (ord(first_char) > 127) or first_char in ['🌟', '🔍', '✨', '💡', '📊', '🎯', '✅', '❌', '⚠️', '📈', '📉', '🔬']
            
            if is_emoji_start:
                # Check if it's a header (short line, no bullet, not a list item)
                is_short = len(line) < 150
                not_list_item = not line.startswith(('* ', '- ', '• ', '1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.', '9.'))
                # Headers often have emoji + space + text pattern
                has_header_pattern = ' ' in line[:10] or len(line.split()) <= 5
                
                if is_short and not_list_item and has_header_pattern:
                    is_header = True
                    header_level = 3
        
        if is_header:
            # Close any open lists
            if in_list:
                formatted.append('</ul>')
                in_list = False
            if in_sublist:
                formatted.append('</ul>')
                in_sublist = False
            
            # Format header with emoji support
            header_style = f"color: #667eea; margin-top: 20px; margin-bottom: 12px; font-size: 18px; font-weight: 700;"
            formatted.append(f'<h{header_level} style="{header_style}">{line}</h{header_level}>')
            continue
        
        # Bullet points (main list items)
        if line.startswith('* ') or line.startswith('- ') or line.startswith('• '):
            if not in_list:
                formatted.append('<ul style="margin: 10px 0; padding-left: 25px; list-style-type: disc;">')
                in_list = True
            
            point = line[2:].strip()
            # Handle bold text in bullet points (**text**)
            point = re.sub(r'\*\*(.+?)\*\*', r'<strong style="color: #4a5568;">\1</strong>', point)
            
            formatted.append(f'<li style="margin: 8px 0; line-height: 1.6; color: #4a5568;">{point}</li>')
            continue
        
        # Sub-bullet points (indented)
        if line.startswith('  * ') or line.startswith('  - ') or line.startswith('  • '):
            if not in_sublist:
                formatted.append('<ul style="margin: 5px 0; padding-left: 20px; list-style-type: circle;">')
                in_sublist = True
            
            point = line[4:].strip()
            point = re.sub(r'\*\*(.+?)\*\*', r'<strong style="color: #4a5568;">\1</strong>', point)
            formatted.append(f'<li style="margin: 5px 0; line-height: 1.5; color: #4a5568; font-size: 14px;">{point}</li>')
            continue
        
        # Numbered lists
        if len(line) > 2 and line[0].isdigit() and line[1] in '. ':
            if not in_list:
                formatted.append('<ul style="margin: 10px 0; padding-left: 25px; list-style-type: decimal;">')
                in_list = True
            
            # Extract number and text
            parts = line.split('.', 1)
            if len(parts) == 2:
                point = parts[1].strip()
                point = re.sub(r'\*\*(.+?)\*\*', r'<strong style="color: #4a5568;">\1</strong>', point)
                formatted.append(f'<li style="margin: 8px 0; line-height: 1.6; color: #4a5568;">{point}</li>')
            continue
        
        # Close lists if we hit regular text
        if in_list and not line.startswith(('*', '-', '•', '  ', '1.', '2.', '3.', '4.', '5.')):
            formatted.append('</ul>')
            in_list = False
        if in_sublist:
            formatted.append('</ul>')
            in_sublist = False
        
        # Regular text paragraphs
        # Handle bold text (**text**)
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong style="color: #4a5568;">\1</strong>', line)
        
        formatted.append(f'<p style="margin: 10px 0; line-height: 1.7; color: #4a5568;">{text}</p>')
    
    # Close any remaining lists
    if in_list:
        formatted.append('</ul>')
    if in_sublist:
        formatted.append('</ul>')
    
    return ''.join(formatted)


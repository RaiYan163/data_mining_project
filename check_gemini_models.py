"""
Script to check available Gemini models for your API key
Run this to see which models are available and supported
"""

import google.generativeai as genai
import os
import sys

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Suppress warnings
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

# ============================================
# GEMINI API KEY - Paste your API key here
# ============================================
GEMINI_API_KEY = "AIzaSyBh6vxPV6MpYZ8Fe0dgemRj-_T--DdFeSY"
# ============================================

print("=" * 60)
print("Gemini API Model Checker")
print("=" * 60)
print()

if not GEMINI_API_KEY:
    print("[ERROR] No API key provided!")
    print("Please set GEMINI_API_KEY in this script.")
    exit(1)

try:
    # Configure API
    genai.configure(api_key=GEMINI_API_KEY)
    print("[OK] API key configured successfully")
    print()
    
    # List all available models
    print("[INFO] Fetching available models...")
    print()
    
    all_models = list(genai.list_models())
    
    if not all_models:
        print("[ERROR] No models found. Please check your API key.")
        exit(1)
    
    # Filter models that support generateContent
    supported_models = []
    for model in all_models:
        if 'generateContent' in model.supported_generation_methods:
            supported_models.append(model)
    
    print(f"[OK] Found {len(supported_models)} model(s) that support 'generateContent':")
    print()
    print("-" * 60)
    
    for i, model in enumerate(supported_models, 1):
        model_name = model.name
        # Extract short name (e.g., 'models/gemini-1.5-flash' -> 'gemini-1.5-flash')
        short_name = model_name.split('/')[-1] if '/' in model_name else model_name
        
        print(f"\n{i}. Model Name: {short_name}")
        print(f"   Full Path: {model_name}")
        print(f"   Display Name: {model.display_name}")
        print(f"   Description: {model.description}")
        print(f"   Supported Methods: {', '.join(model.supported_generation_methods)}")
        
        # Check input/output token limits if available
        if hasattr(model, 'input_token_limit'):
            print(f"   Input Token Limit: {model.input_token_limit:,}")
        if hasattr(model, 'output_token_limit'):
            print(f"   Output Token Limit: {model.output_token_limit:,}")
    
    print()
    print("-" * 60)
    print()
    
    # Recommend models
    print("[INFO] Recommended Models (in order of preference):")
    print()
    
    preferred_order = [
        'gemini-1.5-flash',
        'gemini-1.5-flash-002',
        'gemini-1.5-pro',
        'gemini-1.5-pro-002',
        'gemini-pro'
    ]
    
    found_models = []
    for pref in preferred_order:
        for model in supported_models:
            short_name = model.name.split('/')[-1] if '/' in model.name else model.name
            if pref in short_name.lower():
                if pref not in found_models:
                    found_models.append(pref)
                    print(f"   [OK] {pref} - Available")
                    break
    
    if not found_models:
        print("   [WARNING] None of the preferred models found.")
        print(f"   Using first available: {supported_models[0].name.split('/')[-1]}")
    else:
        print()
        print(f"[BEST] Best choice: {found_models[0]}")
    
    print()
    print("=" * 60)
    print("[OK] Model check complete!")
    print("=" * 60)
    
    # Test the first recommended model
    if found_models:
        test_model = found_models[0]
        print()
        print(f"[TEST] Testing model: {test_model}")
        try:
            model = genai.GenerativeModel(test_model)
            response = model.generate_content("Say 'Hello' in one word.")
            print(f"[OK] Test successful! Response: {response.text}")
        except Exception as e:
            print(f"[ERROR] Test failed: {str(e)}")
    
except Exception as e:
    print()
    print("[ERROR] ERROR occurred:")
    print(f"   {str(e)}")
    print()
    print("Possible issues:")
    print("   1. Invalid API key")
    print("   2. No internet connection")
    print("   3. API quota exceeded")
    print("   4. API service unavailable")
    exit(1)


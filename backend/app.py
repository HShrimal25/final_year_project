# backend/app.py
# Flask API for Breast Cancer Detection System

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import os
from datetime import datetime
import traceback

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
MODEL_PATH = '../model/saved_models/breast_cancer_model.h5'
SCALER_PATH = '../model/saved_models/scaler.pkl'
FEATURE_INFO_PATH = '../model/saved_models/feature_info.json'

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model and scaler
model = None
scaler = None
feature_info = None

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model_and_scaler():
    """Load the trained model and scaler at startup"""
    global model, scaler, feature_info
    
    try:
        print("Loading model...")
        model = keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
        
        print("Loading scaler...")
        scaler = joblib.load(SCALER_PATH)
        print("✅ Scaler loaded successfully")
        
        print("Loading feature info...")
        with open(FEATURE_INFO_PATH, 'r') as f:
            feature_info = json.load(f)
        print("✅ Feature info loaded successfully")
        
        return True
    except Exception as e:
        print(f"❌ Error loading model/scaler: {str(e)}")
        print(traceback.format_exc())
        return False

# Load model at startup
load_model_and_scaler()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def validate_features(features):
    """Validate input features"""
    if not isinstance(features, list):
        return False, "Features must be a list"
    
    if len(features) != feature_info['n_features']:
        return False, f"Expected {feature_info['n_features']} features, got {len(features)}"
    
    try:
        # Try converting to float
        features_array = np.array(features, dtype=np.float32)
        
        # Check for NaN or Inf
        if np.any(np.isnan(features_array)) or np.any(np.isinf(features_array)):
            return False, "Features contain NaN or Inf values"
        
        return True, features_array
    except Exception as e:
        return False, f"Invalid feature values: {str(e)}"

def make_prediction(features):
    """Make prediction using the loaded model"""
    try:
        # Scale features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Make prediction
        prediction_proba = model.predict(features_scaled, verbose=0)[0][0]
        
        # Convert to class
        prediction_class = int(prediction_proba > 0.5)
        prediction_label = feature_info['target_names'][prediction_class]
        
        # Calculate confidence
        confidence = float(prediction_proba if prediction_class == 1 else 1 - prediction_proba)
        
        result = {
            'prediction': prediction_label,
            'prediction_class': prediction_class,
            'confidence': round(confidence * 100, 2),
            'probabilities': {
                'benign': round(float(prediction_proba) * 100, 2),
                'malignant': round((1 - float(prediction_proba)) * 100, 2)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return True, result
    except Exception as e:
        return False, f"Prediction error: {str(e)}"

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Breast Cancer Detection API',
        'version': '1.0.0',
        'status': 'running',
        'endpoints': {
            'health': '/api/health',
            'predict': '/api/predict',
            'model_info': '/api/model-info',
            'features': '/api/features'
        }
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_loaded = model is not None
    scaler_loaded = scaler is not None
    
    return jsonify({
        'status': 'healthy' if (model_loaded and scaler_loaded) else 'unhealthy',
        'model_loaded': model_loaded,
        'scaler_loaded': scaler_loaded,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_name': 'Breast Cancer Detection DNN',
        'model_type': 'Deep Neural Network',
        'framework': 'TensorFlow/Keras',
        'n_features': feature_info['n_features'],
        'target_names': feature_info['target_names'],
        'input_shape': list(model.input_shape),
        'output_shape': list(model.output_shape),
        'n_parameters': model.count_params()
    })

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get list of required features"""
    if feature_info is None:
        return jsonify({'error': 'Feature info not loaded'}), 500
    
    return jsonify({
        'n_features': feature_info['n_features'],
        'feature_names': feature_info['feature_names'],
        'description': 'Features computed from digitized image of fine needle aspirate (FNA) of breast mass'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    try:
        # Check if model is loaded
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model or scaler not loaded',
                'status': 'error'
            }), 500
        
        # Get JSON data
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({
                'error': 'Missing required field: features',
                'status': 'error',
                'example': {
                    'features': [17.99, 10.38, 122.8, ...]  # 30 features
                }
            }), 400
        
        # Validate features
        is_valid, result = validate_features(data['features'])
        
        if not is_valid:
            return jsonify({
                'error': result,
                'status': 'error'
            }), 400
        
        features_array = result
        
        # Make prediction
        success, prediction_result = make_prediction(features_array)
        
        if not success:
            return jsonify({
                'error': prediction_result,
                'status': 'error'
            }), 500
        
        # Return successful prediction
        return jsonify({
            'status': 'success',
            'data': prediction_result
        }), 200
        
    except Exception as e:
        print(f"Error in predict endpoint: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error',
            'details': str(e),
            'status': 'error'
        }), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint for multiple samples"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model or scaler not loaded',
                'status': 'error'
            }), 500
        
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({
                'error': 'Missing required field: samples (list of feature arrays)',
                'status': 'error'
            }), 400
        
        samples = data['samples']
        
        if not isinstance(samples, list) or len(samples) == 0:
            return jsonify({
                'error': 'samples must be a non-empty list',
                'status': 'error'
            }), 400
        
        # Process each sample
        results = []
        for idx, features in enumerate(samples):
            is_valid, result = validate_features(features)
            
            if not is_valid:
                results.append({
                    'sample_index': idx,
                    'error': result,
                    'status': 'failed'
                })
                continue
            
            features_array = result
            success, prediction_result = make_prediction(features_array)
            
            if success:
                results.append({
                    'sample_index': idx,
                    'status': 'success',
                    'data': prediction_result
                })
            else:
                results.append({
                    'sample_index': idx,
                    'error': prediction_result,
                    'status': 'failed'
                })
        
        return jsonify({
            'status': 'success',
            'total_samples': len(samples),
            'successful_predictions': sum(1 for r in results if r.get('status') == 'success'),
            'results': results
        }), 200
        
    except Exception as e:
        print(f"Error in batch_predict endpoint: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'details': str(e),
            'status': 'error'
        }), 500

@app.route('/api/sample-data', methods=['GET'])
def get_sample_data():
    """Get sample feature data for testing"""
    # Sample benign and malignant cases from the dataset
    sample_data = {
        'benign_sample': {
            'features': [13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 
                        0.1885, 0.05766, 0.2699, 0.7886, 2.058, 23.56, 0.008462, 
                        0.0146, 0.02387, 0.01315, 0.0198, 0.0023, 15.11, 19.26, 99.7, 
                        711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259],
            'description': 'Sample features for a benign case'
        },
        'malignant_sample': {
            'features': [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 
                        0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 
                        0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 
                        184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189],
            'description': 'Sample features for a malignant case'
        }
    }
    
    return jsonify(sample_data)

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'error'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error',
        'status': 'error'
    }), 500

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("🏥 BREAST CANCER DETECTION API SERVER")
    print("="*80)
    print("\nStarting server...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Scaler path: {SCALER_PATH}")
    print(f"Feature info path: {FEATURE_INFO_PATH}")
    
    if model is not None and scaler is not None:
        print("\n✅ Server ready!")
        print("API Documentation available at: http://localhost:5000/")
        print("\n" + "="*80 + "\n")
    else:
        print("\n⚠️  Warning: Model or scaler not loaded properly")
        print("Server will start but predictions may fail\n")
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
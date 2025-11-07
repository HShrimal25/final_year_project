# backend/inference.py
# Model inference utilities for Breast Cancer Detection API

import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Union, Any
from config import MODEL_CONFIG, FEATURE_NAMES, VALIDATION_RULES, MODEL_INFO

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelInference:
    """Class for handling model inference operations"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_info = None
        self.is_loaded = False
        
    def load_model(self) -> bool:
        """Load the trained model and scaler"""
        try:
            logger.info("Loading model...")
            self.model = keras.models.load_model(MODEL_CONFIG['model_path'])
            logger.info("✅ Model loaded successfully")
            
            logger.info("Loading scaler...")
            self.scaler = joblib.load(MODEL_CONFIG['scaler_path'])
            logger.info("✅ Scaler loaded successfully")
            
            logger.info("Loading feature info...")
            with open(MODEL_CONFIG['feature_info_path'], 'r') as f:
                self.feature_info = json.load(f)
            logger.info("✅ Feature info loaded successfully")
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading model/scaler: {str(e)}")
            return False
    
    def validate_features(self, features: List[Union[int, float]]) -> Tuple[bool, Union[str, np.ndarray]]:
        """Validate input features"""
        try:
            # Check if features is a list
            if not isinstance(features, list):
                return False, "Features must be a list"
            
            # Check number of features
            if len(features) != VALIDATION_RULES['min_features']:
                return False, f"Expected {VALIDATION_RULES['min_features']} features, got {len(features)}"
            
            # Convert to numpy array
            features_array = np.array(features, dtype=np.float32)
            
            # Check for NaN or Inf values
            if np.any(np.isnan(features_array)) or np.any(np.isinf(features_array)):
                return False, "Features contain NaN or Inf values"
            
            # Validate feature ranges (optional, for key features)
            for i, (feature_name, value) in enumerate(zip(FEATURE_NAMES, features)):
                if feature_name in VALIDATION_RULES['feature_ranges']:
                    min_val, max_val = VALIDATION_RULES['feature_ranges'][feature_name]
                    if not (min_val <= value <= max_val):
                        logger.warning(f"Feature {feature_name} value {value} is outside expected range [{min_val}, {max_val}]")
            
            return True, features_array
            
        except Exception as e:
            return False, f"Invalid feature values: {str(e)}"
    
    def preprocess_features(self, features: np.ndarray) -> np.ndarray:
        """Preprocess features using the loaded scaler"""
        try:
            # Reshape for single sample
            features_reshaped = features.reshape(1, -1)
            
            # Apply scaling
            features_scaled = self.scaler.transform(features_reshaped)
            
            return features_scaled
            
        except Exception as e:
            logger.error(f"Error preprocessing features: {str(e)}")
            raise
    
    def predict(self, features: List[Union[int, float]]) -> Dict[str, Any]:
        """Make prediction on input features"""
        try:
            if not self.is_loaded:
                raise RuntimeError("Model not loaded. Call load_model() first.")
            
            # Validate features
            is_valid, result = self.validate_features(features)
            if not is_valid:
                raise ValueError(result)
            
            features_array = result
            
            # Preprocess features
            features_scaled = self.preprocess_features(features_array)
            
            # Make prediction
            prediction_proba = self.model.predict(features_scaled, verbose=0)[0][0]
            
            # Convert to class
            prediction_class = int(prediction_proba > 0.5)
            prediction_label = self.feature_info['target_names'][prediction_class]
            
            # Calculate confidence
            confidence = float(prediction_proba if prediction_class == 1 else 1 - prediction_proba)
            
            # Create result dictionary
            result = {
                'prediction': prediction_label,
                'prediction_class': prediction_class,
                'confidence': round(confidence * 100, 2),
                'probabilities': {
                    'benign': round(float(prediction_proba) * 100, 2),
                    'malignant': round((1 - float(prediction_proba)) * 100, 2)
                },
                'timestamp': datetime.now().isoformat(),
                'model_version': MODEL_CONFIG['model_version']
            }
            
            logger.info(f"Prediction made: {prediction_label} with {confidence:.2f}% confidence")
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise
    
    def batch_predict(self, features_list: List[List[Union[int, float]]]) -> Dict[str, Any]:
        """Make batch predictions on multiple samples"""
        try:
            if not self.is_loaded:
                raise RuntimeError("Model not loaded. Call load_model() first.")
            
            if not isinstance(features_list, list) or len(features_list) == 0:
                raise ValueError("features_list must be a non-empty list")
            
            results = []
            successful_predictions = 0
            
            for idx, features in enumerate(features_list):
                try:
                    # Validate features
                    is_valid, result = self.validate_features(features)
                    if not is_valid:
                        results.append({
                            'sample_index': idx,
                            'error': result,
                            'status': 'failed'
                        })
                        continue
                    
                    features_array = result
                    
                    # Preprocess features
                    features_scaled = self.preprocess_features(features_array)
                    
                    # Make prediction
                    prediction_proba = self.model.predict(features_scaled, verbose=0)[0][0]
                    
                    # Convert to class
                    prediction_class = int(prediction_proba > 0.5)
                    prediction_label = self.feature_info['target_names'][prediction_class]
                    
                    # Calculate confidence
                    confidence = float(prediction_proba if prediction_class == 1 else 1 - prediction_proba)
                    
                    # Create result dictionary
                    prediction_result = {
                        'sample_index': idx,
                        'status': 'success',
                        'data': {
                            'prediction': prediction_label,
                            'prediction_class': prediction_class,
                            'confidence': round(confidence * 100, 2),
                            'probabilities': {
                                'benign': round(float(prediction_proba) * 100, 2),
                                'malignant': round((1 - float(prediction_proba)) * 100, 2)
                            },
                            'timestamp': datetime.now().isoformat(),
                            'model_version': MODEL_CONFIG['model_version']
                        }
                    }
                    
                    results.append(prediction_result)
                    successful_predictions += 1
                    
                except Exception as e:
                    results.append({
                        'sample_index': idx,
                        'error': str(e),
                        'status': 'failed'
                    })
            
            batch_result = {
                'total_samples': len(features_list),
                'successful_predictions': successful_predictions,
                'failed_predictions': len(features_list) - successful_predictions,
                'success_rate': round((successful_predictions / len(features_list)) * 100, 2),
                'results': results,
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Batch prediction completed: {successful_predictions}/{len(features_list)} successful")
            return batch_result
            
        except Exception as e:
            logger.error(f"Error making batch prediction: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        if not self.is_loaded:
            return {'error': 'Model not loaded'}
        
        return {
            'model_name': MODEL_INFO['name'],
            'model_type': MODEL_INFO['type'],
            'framework': MODEL_INFO['framework'],
            'n_features': len(FEATURE_NAMES),
            'target_names': self.feature_info['target_names'],
            'input_shape': list(self.model.input_shape),
            'output_shape': list(self.model.output_shape),
            'n_parameters': self.model.count_params(),
            'model_version': MODEL_CONFIG['model_version'],
            'dataset': MODEL_INFO['dataset'],
            'description': MODEL_INFO['description']
        }
    
    def get_feature_names(self) -> Dict[str, Any]:
        """Get feature names and information"""
        return {
            'n_features': len(FEATURE_NAMES),
            'feature_names': FEATURE_NAMES,
            'description': 'Features computed from digitized image of fine needle aspirate (FNA) of breast mass',
            'validation_rules': VALIDATION_RULES
        }
    
    def get_sample_data(self) -> Dict[str, Any]:
        """Get sample data for testing"""
        return {
            'benign_sample': {
                'features': MODEL_INFO['SAMPLE_DATA']['benign']['features'],
                'description': 'Sample features for a benign case',
                'expected_label': 'benign'
            },
            'malignant_sample': {
                'features': MODEL_INFO['SAMPLE_DATA']['malignant']['features'],
                'description': 'Sample features for a malignant case',
                'expected_label': 'malignant'
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the model and dependencies"""
        health_status = {
            'status': 'healthy',
            'model_loaded': self.is_loaded,
            'scaler_loaded': self.scaler is not None,
            'feature_info_loaded': self.feature_info is not None,
            'timestamp': datetime.now().isoformat()
        }
        
        if not all([self.is_loaded, self.scaler is not None, self.feature_info is not None]):
            health_status['status'] = 'unhealthy'
        
        # Test prediction with sample data
        try:
            if self.is_loaded:
                sample_features = MODEL_INFO['SAMPLE_DATA']['benign']['features']
                test_prediction = self.predict(sample_features)
                health_status['test_prediction'] = {
                    'status': 'success',
                    'prediction': test_prediction['prediction'],
                    'confidence': test_prediction['confidence']
                }
            else:
                health_status['test_prediction'] = {
                    'status': 'skipped',
                    'reason': 'Model not loaded'
                }
        except Exception as e:
            health_status['test_prediction'] = {
                'status': 'failed',
                'error': str(e)
            }
        
        return health_status

# Global instance
model_inference = ModelInference()

# Convenience functions
def load_model():
    """Load the model (convenience function)"""
    return model_inference.load_model()

def predict(features):
    """Make prediction (convenience function)"""
    return model_inference.predict(features)

def batch_predict(features_list):
    """Make batch prediction (convenience function)"""
    return model_inference.batch_predict(features_list)

def get_model_info():
    """Get model info (convenience function)"""
    return model_inference.get_model_info()

def get_feature_names():
    """Get feature names (convenience function)"""
    return model_inference.get_feature_names()

def get_sample_data():
    """Get sample data (convenience function)"""
    return model_inference.get_sample_data()

def health_check():
    """Perform health check (convenience function)"""
    return model_inference.health_check()

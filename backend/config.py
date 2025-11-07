# backend/config.py
# Configuration settings for Breast Cancer Detection API

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# Model Configuration
MODEL_CONFIG = {
    'model_path': os.path.join(BASE_DIR.parent, 'model', 'saved_models', 'breast_cancer_model.h5'),
    'scaler_path': os.path.join(BASE_DIR.parent, 'model', 'saved_models', 'scaler.pkl'),
    'feature_info_path': os.path.join(BASE_DIR.parent, 'model', 'saved_models', 'feature_info.json'),
    'model_version': '1.0.0'
}

# API Configuration
API_CONFIG = {
    'title': 'Breast Cancer Detection API',
    'description': 'AI-powered breast cancer detection system using deep learning',
    'version': '1.0.0',
    'docs_url': '/docs',
    'contact': {
        'name': 'Development Team',
        'email': 'dev@breastcancer-detection.com'
    }
}

# Server Configuration
SERVER_CONFIG = {
    'host': os.getenv('FLASK_HOST', '0.0.0.0'),
    'port': int(os.getenv('FLASK_PORT', 5000)),
    'debug': os.getenv('FLASK_DEBUG', 'False').lower() == 'true',
    'max_content_length': 16 * 1024 * 1024  # 16MB max file size
}

# Upload Configuration
UPLOAD_CONFIG = {
    'upload_folder': os.path.join(BASE_DIR, 'uploads'),
    'allowed_extensions': {'csv', 'json', 'txt'},
    'max_file_size': 16 * 1024 * 1024  # 16MB
}

# Security Configuration
SECURITY_CONFIG = {
    'secret_key': os.getenv('SECRET_KEY', 'your-secret-key-here-change-in-production'),
    'cors_origins': ['http://localhost:3000', 'http://localhost:5173'],  # React dev servers
    'rate_limit': '100 per hour'
}

# Database Configuration (for future expansion)
DATABASE_CONFIG = {
    'type': os.getenv('DB_TYPE', 'sqlite'),
    'url': os.getenv('DATABASE_URL', 'sqlite:///breast_cancer.db'),
    'pool_size': int(os.getenv('DB_POOL_SIZE', 10))
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': os.getenv('LOG_LEVEL', 'INFO'),
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': os.path.join(BASE_DIR, 'logs', 'api.log')
}

# Feature Names (from Wisconsin dataset)
FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Model Information
MODEL_INFO = {
    'name': 'Breast Cancer Detection DNN',
    'type': 'Deep Neural Network',
    'framework': 'TensorFlow/Keras',
    'description': 'Deep learning model for breast cancer classification using Wisconsin Diagnostic Dataset',
    'input_features': 30,
    'target_classes': ['malignant', 'benign'],
    'dataset': 'Breast Cancer Wisconsin (Diagnostic) Dataset',
    'n_samples': 569,
    'accuracy_target': 0.96
}

# Sample Data for Testing
SAMPLE_DATA = {
    'benign': {
        'features': [
            13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766,
            0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023,
            15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259
        ],
        'label': 'benign'
    },
    'malignant': {
        'features': [
            17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
            1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
            25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
        ],
        'label': 'malignant'
    }
}

# Add SAMPLE_DATA to MODEL_INFO
MODEL_INFO['SAMPLE_DATA'] = SAMPLE_DATA

# Validation Rules
VALIDATION_RULES = {
    'min_features': 30,
    'max_features': 30,
    'allowed_value_types': [int, float],
    'feature_ranges': {
        'radius_mean': (6.981, 28.11),
        'texture_mean': (9.71, 39.28),
        'perimeter_mean': (43.79, 188.5),
        'area_mean': (143.5, 2501.0),
        'smoothness_mean': (0.05263, 0.1634),
        'compactness_mean': (0.01938, 0.3454),
        'concavity_mean': (0.0, 0.4268),
        'concave points_mean': (0.0, 0.2012),
        'symmetry_mean': (0.106, 0.304),
        'fractal_dimension_mean': (0.04996, 0.09744)
    }
}

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        UPLOAD_CONFIG['upload_folder'],
        os.path.dirname(LOGGING_CONFIG['file'])
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Initialize directories
create_directories()

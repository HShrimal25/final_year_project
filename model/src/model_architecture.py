# model/src/model_architecture.py
# Model architecture definitions for Breast Cancer Detection

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from typing import Tuple, Dict, Any
import json


class BreastCancerModel:
    """Class for creating and managing the breast cancer detection model architecture"""
    
    def __init__(self, input_dim: int = 30):
        """
        Initialize the model architecture
        
        Args:
            input_dim (int): Number of input features (default: 30 for Wisconsin dataset)
        """
        self.input_dim = input_dim
        self.model = None
        self.model_name = "Breast_Cancer_Detection_DNN"
        
    def create_dnn_model(self, 
                        dropout_rate: float = 0.3,
                        l2_reg: float = 0.001,
                        learning_rate: float = 0.001) -> keras.Model:
        """
        Create a Deep Neural Network model for breast cancer classification
        
        Args:
            dropout_rate (float): Dropout rate for regularization
            l2_reg (float): L2 regularization factor
            learning_rate (float): Learning rate for optimizer
            
        Returns:
            keras.Model: Compiled DNN model
        """
        
        # Input layer
        inputs = keras.Input(shape=(self.input_dim,), name='input_features')
        
        # First hidden layer
        x = layers.Dense(128, 
                       activation='relu',
                       kernel_regularizer=regularizers.l2(l2_reg),
                       name='dense_1')(inputs)
        x = layers.BatchNormalization(name='batch_norm_1')(x)
        x = layers.Dropout(dropout_rate, name='dropout_1')(x)
        
        # Second hidden layer
        x = layers.Dense(64,
                       activation='relu',
                       kernel_regularizer=regularizers.l2(l2_reg),
                       name='dense_2')(x)
        x = layers.BatchNormalization(name='batch_norm_2')(x)
        x = layers.Dropout(dropout_rate, name='dropout_2')(x)
        
        # Third hidden layer
        x = layers.Dense(32,
                       activation='relu',
                       kernel_regularizer=regularizers.l2(l2_reg),
                       name='dense_3')(x)
        x = layers.BatchNormalization(name='batch_norm_3')(x)
        x = layers.Dropout(dropout_rate * 0.7, name='dropout_3')(x)  # Reduced dropout
        
        # Fourth hidden layer
        x = layers.Dense(16,
                       activation='relu',
                       kernel_regularizer=regularizers.l2(l2_reg),
                       name='dense_4')(x)
        x = layers.Dropout(dropout_rate * 0.5, name='dropout_4')(x)  # Further reduced dropout
        
        # Output layer (binary classification)
        outputs = layers.Dense(1, 
                             activation='sigmoid',
                             name='output')(x)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc'),
                keras.metrics.TruePositives(name='tp'),
                keras.metrics.FalsePositives(name='fp'),
                keras.metrics.TrueNegatives(name='tn'),
                keras.metrics.FalseNegatives(name='fn')
            ]
        )
        
        self.model = model
        return model
    
    def create_cnn_model(self, 
                        input_shape: Tuple[int, int, int] = (6, 5, 1),
                        dropout_rate: float = 0.3,
                        learning_rate: float = 0.001) -> keras.Model:
        """
        Create a CNN model for image-based breast cancer classification
        
        Args:
            input_shape (tuple): Input shape for CNN (height, width, channels)
            dropout_rate (float): Dropout rate for regularization
            learning_rate (float): Learning rate for optimizer
            
        Returns:
            keras.Model: Compiled CNN model
        """
        
        # Input layer
        inputs = keras.Input(shape=input_shape, name='input_image')
        
        # First Convolutional Block
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1')(inputs)
        x = layers.BatchNormalization(name='bn1')(x)
        x = layers.MaxPooling2D((2, 2), name='pool1')(x)
        x = layers.Dropout(dropout_rate, name='drop1')(x)
        
        # Second Convolutional Block
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2')(x)
        x = layers.BatchNormalization(name='bn2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool2')(x)
        x = layers.Dropout(dropout_rate, name='drop2')(x)
        
        # Flatten and Dense layers
        x = layers.Flatten(name='flatten')(x)
        x = layers.Dense(128, activation='relu', name='dense1')(x)
        x = layers.BatchNormalization(name='bn3')(x)
        x = layers.Dropout(dropout_rate, name='drop3')(x)
        
        x = layers.Dense(64, activation='relu', name='dense2')(x)
        x = layers.BatchNormalization(name='bn4')(x)
        x = layers.Dropout(dropout_rate * 0.5, name='drop4')(x)
        
        # Output layer
        outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name=f"{self.model_name}_CNN")
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        return model
    
    def create_ensemble_model(self, 
                           n_models: int = 3,
                           dropout_rate: float = 0.3,
                           learning_rate: float = 0.001) -> keras.Model:
        """
        Create an ensemble model combining multiple DNN models
        
        Args:
            n_models (int): Number of models in ensemble
            dropout_rate (float): Dropout rate for regularization
            learning_rate (float): Learning rate for optimizer
            
        Returns:
            keras.Model: Compiled ensemble model
        """
        
        # Input layer
        inputs = keras.Input(shape=(self.input_dim,), name='input_features')
        
        # Create multiple sub-models
        model_outputs = []
        for i in range(n_models):
            # Vary architecture for diversity
            units = [128, 64, 32, 16]
            if i % 2 == 0:
                units = [96, 48, 24, 12]
            
            x = inputs
            for j, unit in enumerate(units):
                x = layers.Dense(unit, activation='relu', name=f'model_{i}_dense_{j}')(x)
                x = layers.BatchNormalization(name=f'model_{i}_bn_{j}')(x)
                if j < len(units) - 1:  # No dropout before final layer
                    x = layers.Dropout(dropout_rate * (0.8 ** j), name=f'model_{i}_dropout_{j}')(x)
            
            model_outputs.append(x)
        
        # Combine model outputs
        if n_models > 1:
            # Average the outputs
            combined = layers.Average(name='ensemble_avg')(model_outputs)
        else:
            combined = model_outputs[0]
        
        # Final output layer
        outputs = layers.Dense(1, activation='sigmoid', name='output')(combined)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name=f"{self.model_name}_Ensemble")
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        return model
    
    def get_model_summary(self) -> str:
        """Get model summary as string"""
        if self.model is None:
            return "Model not created yet. Call create_dnn_model() first."
        
        import io
        stream = io.StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
        return stream.getvalue()
    
    def save_model_architecture(self, filepath: str) -> None:
        """Save model architecture to JSON file"""
        if self.model is None:
            raise ValueError("Model not created yet.")
        
        model_config = {
            'model_name': self.model.name,
            'input_dim': self.input_dim,
            'architecture': self.model.to_json(),
            'total_parameters': self.model.count_params(),
            'layers': []
        }
        
        for i, layer in enumerate(self.model.layers):
            layer_info = {
                'name': layer.name,
                'type': layer.__class__.__name__,
                'input_shape': layer.input_shape,
                'output_shape': layer.output_shape,
                'parameters': layer.count_params()
            }
            model_config['layers'].append(layer_info)
        
        with open(filepath, 'w') as f:
            json.dump(model_config, f, indent=2)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information"""
        if self.model is None:
            return {'error': 'Model not created yet'}
        
        return {
            'model_name': self.model.name,
            'input_dim': self.input_dim,
            'total_parameters': self.model.count_params(),
            'trainable_parameters': sum([layer.count_params() for layer in self.model.trainable_weights]),
            'non_trainable_parameters': sum([layer.count_params() for layer in self.model.non_trainable_weights]),
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'layers_count': len(self.model.layers),
            'layer_details': [
                {
                    'name': layer.name,
                    'type': layer.__class__.__name__,
                    'trainable': layer.trainable,
                    'parameters': layer.count_params()
                }
                for layer in self.model.layers
            ]
        }


def create_default_model(input_dim: int = 30) -> keras.Model:
    """
    Create the default DNN model for breast cancer detection
    
    Args:
        input_dim (int): Number of input features
        
    Returns:
        keras.Model: Compiled DNN model
    """
    model_builder = BreastCancerModel(input_dim)
    return model_builder.create_dnn_model()


def create_model_from_config(config: Dict[str, Any]) -> keras.Model:
    """
    Create model from configuration dictionary
    
    Args:
        config (dict): Model configuration
        
    Returns:
        keras.Model: Compiled model
    """
    model_type = config.get('type', 'dnn')
    input_dim = config.get('input_dim', 30)
    
    model_builder = BreastCancerModel(input_dim)
    
    if model_type == 'dnn':
        return model_builder.create_dnn_model(
            dropout_rate=config.get('dropout_rate', 0.3),
            l2_reg=config.get('l2_reg', 0.001),
            learning_rate=config.get('learning_rate', 0.001)
        )
    elif model_type == 'cnn':
        return model_builder.create_cnn_model(
            input_shape=config.get('input_shape', (6, 5, 1)),
            dropout_rate=config.get('dropout_rate', 0.3),
            learning_rate=config.get('learning_rate', 0.001)
        )
    elif model_type == 'ensemble':
        return model_builder.create_ensemble_model(
            n_models=config.get('n_models', 3),
            dropout_rate=config.get('dropout_rate', 0.3),
            learning_rate=config.get('learning_rate', 0.001)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Example usage
    print("Creating default DNN model...")
    model = create_default_model()
    print(f"Model created with {model.count_params()} parameters")
    
    # Save model architecture
    model_builder = BreastCancerModel()
    model_builder.model = model
    model_builder.save_model_architecture('../saved_models/model_architecture.json')
    print("Model architecture saved to ../saved_models/model_architecture.json")
    
    # Print model info
    model_info = model_builder.get_model_info()
    print(f"\nModel Information:")
    for key, value in model_info.items():
        if key != 'layer_details':
            print(f"  {key}: {value}")

# Breast Cancer Detection - Model Training
# Complete training pipeline using Wisconsin Diagnostic Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import joblib
import json

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================

def load_and_explore_data():
    """Load breast cancer dataset and perform initial exploration"""
    print("\n" + "="*80)
    print("STEP 1: LOADING AND EXPLORING DATA")
    print("="*80)
    
    # Load dataset
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFeatures: {data.feature_names[:5]}... ({len(data.feature_names)} total)")
    print(f"\nTarget classes: {data.target_names}")
    print(f"\nClass distribution:\n{df['target'].value_counts()}")
    
    # Check for missing values
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    
    # Statistical summary
    print("\nDataset statistics:")
    print(df.describe())
    
    return df, data

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

def preprocess_data(df):
    """Preprocess data: split, scale, and prepare for training"""
    print("\n" + "="*80)
    print("STEP 2: DATA PREPROCESSING")
    print("="*80)
    
    # Separate features and target
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    # Split data: 70% train, 15% validation, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )  # 0.176 * 0.85 ≈ 0.15 of total
    
    print(f"\nData split:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nFeatures scaled using StandardScaler")
    print(f"Sample mean after scaling: {X_train_scaled.mean():.6f}")
    print(f"Sample std after scaling: {X_train_scaled.std():.6f}")
    
    # Save scaler for later use
    joblib.dump(scaler, '../saved_models/scaler.pkl')
    print("\nScaler saved to: ../saved_models/scaler.pkl")
    
    return (X_train_scaled, X_val_scaled, X_test_scaled, 
            y_train, y_val, y_test, scaler)

# ============================================================================
# 3. MODEL ARCHITECTURE
# ============================================================================

def create_model(input_dim):
    """Create deep neural network architecture"""
    print("\n" + "="*80)
    print("STEP 3: BUILDING MODEL ARCHITECTURE")
    print("="*80)
    
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(input_dim,)),
        
        # First hidden layer
        layers.Dense(128, activation='relu', name='dense_1'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second hidden layer
        layers.Dense(64, activation='relu', name='dense_2'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Third hidden layer
        layers.Dense(32, activation='relu', name='dense_3'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Fourth hidden layer
        layers.Dense(16, activation='relu', name='dense_4'),
        layers.Dropout(0.2),
        
        # Output layer (binary classification)
        layers.Dense(1, activation='sigmoid', name='output')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc')
        ]
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    return model

# ============================================================================
# 4. MODEL TRAINING
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val):
    """Train the model with callbacks"""
    print("\n" + "="*80)
    print("STEP 4: TRAINING MODEL")
    print("="*80)
    
    # Define callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    model_checkpoint = ModelCheckpoint(
        '../saved_models/best_model.h5',
        monitor='val_auc',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=32,
        callbacks=[early_stopping, model_checkpoint, reduce_lr],
        verbose=1
    )
    
    return history

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, history):
    """Comprehensive model evaluation"""
    print("\n" + "="*80)
    print("STEP 5: MODEL EVALUATION")
    print("="*80)
    
    # Predictions
    y_pred_proba = model.predict(X_test).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Malignant', 'Benign']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc': auc(*roc_curve(y_test, y_pred_proba)[:2])
    }
    
    print("\nFinal Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric.capitalize()}: {value:.4f}")
    
    # Save metrics
    with open('../saved_models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics, y_pred, y_pred_proba

# ============================================================================
# 6. VISUALIZATION
# ============================================================================

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train')
    axes[0, 1].plot(history.history['val_loss'], label='Validation')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # AUC
    axes[1, 0].plot(history.history['auc'], label='Train')
    axes[1, 0].plot(history.history['val_auc'], label='Validation')
    axes[1, 0].set_title('Model AUC')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Precision & Recall
    axes[1, 1].plot(history.history['precision'], label='Precision')
    axes[1, 1].plot(history.history['recall'], label='Recall')
    axes[1, 1].set_title('Precision & Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('../saved_models/training_history.png', dpi=300, bbox_inches='tight')
    print("\nTraining history plot saved to: ../saved_models/training_history.png")

def plot_confusion_matrix(y_test, y_pred):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Malignant', 'Benign'],
                yticklabels=['Malignant', 'Benign'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('../saved_models/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix plot saved to: ../saved_models/confusion_matrix.png")

def plot_roc_curve(y_test, y_pred_proba):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('../saved_models/roc_curve.png', dpi=300, bbox_inches='tight')
    print("ROC curve plot saved to: ../saved_models/roc_curve.png")

# ============================================================================
# 7. MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""
    print("\n" + "="*80)
    print("BREAST CANCER DETECTION - DEEP LEARNING TRAINING PIPELINE")
    print("="*80)
    
    # Create directories
    import os
    os.makedirs('../saved_models', exist_ok=True)
    
    # Step 1: Load data
    df, data = load_and_explore_data()
    
    # Step 2: Preprocess
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_data(df)
    
    # Step 3: Create model
    model = create_model(input_dim=X_train.shape[1])
    
    # Step 4: Train model
    history = train_model(model, X_train, y_train, X_val, y_val)
    
    # Step 5: Evaluate model
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, history)
    
    # Step 6: Visualizations
    print("\n" + "="*80)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*80)
    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_pred_proba)
    
    # Save final model
    model.save('../saved_models/breast_cancer_model.h5')
    print("\n" + "="*80)
    print("Final model saved to: ../saved_models/breast_cancer_model.h5")
    print("="*80)
    
    # Save feature names
    feature_info = {
        'feature_names': data.feature_names.tolist(),
        'target_names': data.target_names.tolist(),
        'n_features': len(data.feature_names)
    }
    with open('../saved_models/feature_info.json', 'w') as f:
        json.dump(feature_info, f, indent=2)
    
    print("\n✅ Training pipeline completed successfully!")
    print(f"\n📊 Final Model Performance:")
    print(f"   Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"   Precision: {metrics['precision']*100:.2f}%")
    print(f"   Recall: {metrics['recall']*100:.2f}%")
    print(f"   F1-Score: {metrics['f1_score']*100:.2f}%")
    print(f"   ROC-AUC: {metrics['auc']*100:.2f}%")
    
    return model, metrics, history

if __name__ == "__main__":
    model, metrics, history = main()
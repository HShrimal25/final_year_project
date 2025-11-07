# model/src/evaluate.py
# Model evaluation utilities for Breast Cancer Detection

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score, learning_curve
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import json
import logging
from datetime import datetime
import tensorflow as tf
from tensorflow import keras

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BreastCancerModelEvaluator:
    """Class for evaluating breast cancer detection models"""
    
    def __init__(self, class_names: List[str] = None):
        """
        Initialize the model evaluator
        
        Args:
            class_names (List[str]): List of class names for better visualization
        """
        self.class_names = class_names or ['benign', 'malignant']
        self.evaluation_history = []
        
    def basic_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray, 
                        y_pred_proba: np.ndarray = None) -> Dict[str, Any]:
        """
        Perform basic model evaluation
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            y_pred_proba (np.ndarray): Predicted probabilities (optional)
            
        Returns:
            Dict: Evaluation metrics
        """
        try:
            metrics = {}
            
            # Basic metrics
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
            metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')
            
            # Class-specific metrics
            metrics['precision_per_class'] = precision_score(y_true, y_pred, average=None)
            metrics['recall_per_class'] = recall_score(y_true, y_pred, average=None)
            metrics['f1_score_per_class'] = f1_score(y_true, y_pred, average=None)
            
            # ROC AUC if probabilities are provided
            if y_pred_proba is not None:
                if len(y_pred_proba.shape) == 1:
                    # Binary classification with single probability
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
                    metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
                else:
                    # Multi-class or multi-label
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
                    metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            metrics['confusion_matrix'] = cm.tolist()
            
            # Classification report
            report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
            metrics['classification_report'] = report
            
            logger.info("Basic evaluation completed")
            return metrics
            
        except Exception as e:
            logger.error(f"Error in basic evaluation: {str(e)}")
            raise
    
    def detailed_evaluation(self, model: keras.Model, X_test: np.ndarray, 
                          y_test: np.ndarray, X_train: np.ndarray = None,
                          y_train: np.ndarray = None) -> Dict[str, Any]:
        """
        Perform detailed model evaluation
        
        Args:
            model (keras.Model): Trained model
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            X_train (np.ndarray): Training features (optional)
            y_train (np.ndarray): Training labels (optional)
            
        Returns:
            Dict: Comprehensive evaluation results
        """
        try:
            results = {}
            
            # Get predictions
            y_pred_proba = model.predict(X_test, verbose=0)
            if y_pred_proba.shape[1] == 1:
                y_pred_proba = y_pred_proba.flatten()
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = np.argmax(y_pred_proba, axis=1)
                y_pred_proba = y_pred_proba[:, 1]  # Probability of positive class
            
            # Basic evaluation
            results['basic_metrics'] = self.basic_evaluation(y_test, y_pred, y_pred_proba)
            
            # Training performance (if training data provided)
            if X_train is not None and y_train is not None:
                train_pred_proba = model.predict(X_train, verbose=0)
                if train_pred_proba.shape[1] == 1:
                    train_pred_proba = train_pred_proba.flatten()
                    train_pred = (train_pred_proba > 0.5).astype(int)
                else:
                    train_pred = np.argmax(train_pred_proba, axis=1)
                
                train_metrics = self.basic_evaluation(y_train, train_pred, train_pred_proba)
                results['training_metrics'] = train_metrics
                
                # Check for overfitting
                train_acc = train_metrics['accuracy']
                test_acc = results['basic_metrics']['accuracy']
                overfitting_gap = train_acc - test_acc
                results['overfitting_analysis'] = {
                    'train_accuracy': train_acc,
                    'test_accuracy': test_acc,
                    'overfitting_gap': overfitting_gap,
                    'overfitting_detected': overfitting_gap > 0.1
                }
            
            # ROC curve data
            fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
            results['roc_curve'] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            }
            
            # Precision-Recall curve data
            precision, recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
            results['precision_recall_curve'] = {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': pr_thresholds.tolist()
            }
            
            # Optimal threshold analysis
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = roc_thresholds[optimal_idx]
            results['optimal_threshold'] = {
                'threshold': float(optimal_threshold),
                'tpr_at_threshold': float(tpr[optimal_idx]),
                'fpr_at_threshold': float(fpr[optimal_idx])
            }
            
            # Error analysis
            results['error_analysis'] = self.analyze_errors(y_test, y_pred, y_pred_proba)
            
            logger.info("Detailed evaluation completed")
            return results
            
        except Exception as e:
            logger.error(f"Error in detailed evaluation: {str(e)}")
            raise
    
    def analyze_errors(self, y_true: np.ndarray, y_pred: np.ndarray, 
                     y_pred_proba: np.ndarray) -> Dict[str, Any]:
        """
        Analyze prediction errors
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            y_pred_proba (np.ndarray): Predicted probabilities
            
        Returns:
            Dict: Error analysis results
        """
        try:
            error_analysis = {}
            
            # Find misclassified samples
            misclassified_mask = y_true != y_pred
            misclassified_indices = np.where(misclassified_mask)[0]
            
            error_analysis['total_errors'] = len(misclassified_indices)
            error_analysis['error_rate'] = len(misclassified_indices) / len(y_true)
            
            if len(misclassified_indices) > 0:
                # Analyze confidence in errors
                error_confidences = []
                for idx in misclassified_indices:
                    confidence = y_pred_proba[idx] if y_pred[idx] == 1 else 1 - y_pred_proba[idx]
                    error_confidences.append(confidence)
                
                error_analysis['error_confidence_stats'] = {
                    'mean': np.mean(error_confidences),
                    'std': np.std(error_confidences),
                    'min': np.min(error_confidences),
                    'max': np.max(error_confidences)
                }
                
                # False positives and false negatives
                fp_mask = (y_true == 0) & (y_pred == 1)  # False positives
                fn_mask = (y_true == 1) & (y_pred == 0)  # False negatives
                
                error_analysis['false_positives'] = int(np.sum(fp_mask))
                error_analysis['false_negatives'] = int(np.sum(fn_mask))
                
                if np.sum(fp_mask) > 0:
                    error_analysis['fp_confidence_stats'] = {
                        'mean': np.mean(y_pred_proba[fp_mask]),
                        'std': np.std(y_pred_proba[fp_mask])
                    }
                
                if np.sum(fn_mask) > 0:
                    error_analysis['fn_confidence_stats'] = {
                        'mean': np.mean(1 - y_pred_proba[fn_mask]),
                        'std': np.std(1 - y_pred_proba[fn_mask])
                    }
            
            return error_analysis
            
        except Exception as e:
            logger.error(f"Error in error analysis: {str(e)}")
            raise
    
    def cross_validation_evaluation(self, model_builder, X: np.ndarray, y: np.ndarray, 
                                 cv: int = 5, scoring: str = 'accuracy') -> Dict[str, Any]:
        """
        Perform cross-validation evaluation
        
        Args:
            model_builder: Function that returns a compiled model
            X (np.ndarray): Features
            y (np.ndarray): Labels
            cv (int): Number of cross-validation folds
            scoring (str): Scoring metric
            
        Returns:
            Dict: Cross-validation results
        """
        try:
            # Note: This is a simplified version for Keras models
            # For full cross-validation, you might want to use sklearn's KFold
            
            cv_scores = []
            cv_histories = []
            
            # Simple manual cross-validation
            fold_size = len(X) // cv
            
            for i in range(cv):
                # Create train/validation split
                start = i * fold_size
                end = (i + 1) * fold_size if i < cv - 1 else len(X)
                
                X_val_fold = X[start:end]
                y_val_fold = y[start:end]
                X_train_fold = np.concatenate([X[:start], X[end:]])
                y_train_fold = np.concatenate([y[:start], y[end:]])
                
                # Create and train model
                model = model_builder()
                history = model.fit(
                    X_train_fold, y_train_fold,
                    validation_data=(X_val_fold, y_val_fold),
                    epochs=50,
                    batch_size=32,
                    verbose=0
                )
                
                # Evaluate on validation fold
                val_score = model.evaluate(X_val_fold, y_val_fold, verbose=0)[1]  # Accuracy
                cv_scores.append(val_score)
                cv_histories.append(history.history)
            
            cv_results = {
                'cv_scores': cv_scores,
                'mean_score': np.mean(cv_scores),
                'std_score': np.std(cv_scores),
                'cv_histories': cv_histories
            }
            
            logger.info(f"Cross-validation completed. Mean score: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
            return cv_results
            
        except Exception as e:
            logger.error(f"Error in cross-validation evaluation: {str(e)}")
            raise
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            save_path: str = None, show_plot: bool = True) -> None:
        """
        Plot confusion matrix
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            save_path (str): Path to save the plot
            show_plot (bool): Whether to show the plot
        """
        try:
            cm = confusion_matrix(y_true, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.class_names, yticklabels=self.class_names)
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Confusion matrix saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
                
        except Exception as e:
            logger.error(f"Error plotting confusion matrix: {str(e)}")
            raise
    
    def plot_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                     save_path: str = None, show_plot: bool = True) -> None:
        """
        Plot ROC curve
        
        Args:
            y_true (np.ndarray): True labels
            y_pred_proba (np.ndarray): Predicted probabilities
            save_path (str): Path to save the plot
            show_plot (bool): Whether to show the plot
        """
        try:
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = roc_auc_score(y_true, y_pred_proba)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"ROC curve saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
                
        except Exception as e:
            logger.error(f"Error plotting ROC curve: {str(e)}")
            raise
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                                   save_path: str = None, show_plot: bool = True) -> None:
        """
        Plot Precision-Recall curve
        
        Args:
            y_true (np.ndarray): True labels
            y_pred_proba (np.ndarray): Predicted probabilities
            save_path (str): Path to save the plot
            show_plot (bool): Whether to show the plot
        """
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            avg_precision = average_precision_score(y_true, y_pred_proba)
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, color='blue', lw=2, 
                    label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.legend(loc="lower left")
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Precision-Recall curve saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
                
        except Exception as e:
            logger.error(f"Error plotting Precision-Recall curve: {str(e)}")
            raise
    
    def plot_learning_curves(self, history: keras.callbacks.History,
                           save_path: str = None, show_plot: bool = True) -> None:
        """
        Plot learning curves from training history
        
        Args:
            history (keras.callbacks.History): Training history
            save_path (str): Path to save the plot
            show_plot (bool): Whether to show the plot
        """
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Plot training & validation accuracy values
            ax1.plot(history.history['accuracy'], label='Train')
            ax1.plot(history.history['val_accuracy'], label='Validation')
            ax1.set_title('Model Accuracy')
            ax1.set_ylabel('Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.legend()
            ax1.grid(True)
            
            # Plot training & validation loss values
            ax2.plot(history.history['loss'], label='Train')
            ax2.plot(history.history['val_loss'], label='Validation')
            ax2.set_title('Model Loss')
            ax2.set_ylabel('Loss')
            ax2.set_xlabel('Epoch')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Learning curves saved to {save_path}")
            
            if show_plot:
                plt.show()
            else:
                plt.close()
                
        except Exception as e:
            logger.error(f"Error plotting learning curves: {str(e)}")
            raise
    
    def save_evaluation_report(self, evaluation_results: Dict[str, Any], 
                            filepath: str) -> None:
        """
        Save evaluation results to JSON file
        
        Args:
            evaluation_results (Dict): Evaluation results
            filepath (str): Path to save the report
        """
        try:
            # Convert numpy arrays to lists for JSON serialization
            results_copy = evaluation_results.copy()
            
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_numpy(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                else:
                    return obj
            
            results_json = convert_numpy(results_copy)
            
            # Add timestamp
            results_json['evaluation_timestamp'] = datetime.now().isoformat()
            
            with open(filepath, 'w') as f:
                json.dump(results_json, f, indent=2)
            
            logger.info(f"Evaluation report saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving evaluation report: {str(e)}")
            raise
    
    def generate_evaluation_summary(self, evaluation_results: Dict[str, Any]) -> str:
        """
        Generate a human-readable evaluation summary
        
        Args:
            evaluation_results (Dict): Evaluation results
            
        Returns:
            str: Evaluation summary
        """
        try:
            summary = []
            summary.append("=== Model Evaluation Summary ===\n")
            
            if 'basic_metrics' in evaluation_results:
                metrics = evaluation_results['basic_metrics']
                summary.append("Basic Metrics:")
                summary.append(f"  Accuracy: {metrics['accuracy']:.4f}")
                summary.append(f"  Precision: {metrics['precision']:.4f}")
                summary.append(f"  Recall: {metrics['recall']:.4f}")
                summary.append(f"  F1-Score: {metrics['f1_score']:.4f}")
                
                if 'roc_auc' in metrics:
                    summary.append(f"  ROC AUC: {metrics['roc_auc']:.4f}")
                    summary.append(f"  Average Precision: {metrics['average_precision']:.4f}")
                
                summary.append("")
                
                # Confusion matrix summary
                cm = np.array(metrics['confusion_matrix'])
                summary.append("Confusion Matrix:")
                summary.append(f"  True Negatives: {cm[0,0]}")
                summary.append(f"  False Positives: {cm[0,1]}")
                summary.append(f"  False Negatives: {cm[1,0]}")
                summary.append(f"  True Positives: {cm[1,1]}")
                summary.append("")
            
            if 'overfitting_analysis' in evaluation_results:
                overfitting = evaluation_results['overfitting_analysis']
                summary.append("Overfitting Analysis:")
                summary.append(f"  Training Accuracy: {overfitting['train_accuracy']:.4f}")
                summary.append(f"  Test Accuracy: {overfitting['test_accuracy']:.4f}")
                summary.append(f"  Overfitting Gap: {overfitting['overfitting_gap']:.4f}")
                summary.append(f"  Overfitting Detected: {'Yes' if overfitting['overfitting_detected'] else 'No'}")
                summary.append("")
            
            if 'error_analysis' in evaluation_results:
                error_analysis = evaluation_results['error_analysis']
                summary.append("Error Analysis:")
                summary.append(f"  Total Errors: {error_analysis['total_errors']}")
                summary.append(f"  Error Rate: {error_analysis['error_rate']:.4f}")
                summary.append(f"  False Positives: {error_analysis['false_positives']}")
                summary.append(f"  False Negatives: {error_analysis['false_negatives']}")
                
                if 'error_confidence_stats' in error_analysis:
                    stats = error_analysis['error_confidence_stats']
                    summary.append(f"  Mean Error Confidence: {stats['mean']:.4f}")
            
            return "\n".join(summary)
            
        except Exception as e:
            logger.error(f"Error generating evaluation summary: {str(e)}")
            return f"Error generating summary: {str(e)}"


if __name__ == "__main__":
    # Example usage
    print("Breast Cancer Model Evaluation Example")
    print("=" * 50)
    
    # Create dummy data for demonstration
    np.random.seed(42)
    n_samples = 1000
    X_dummy = np.random.randn(n_samples, 30)
    y_dummy = np.random.randint(0, 2, n_samples)
    y_pred_dummy = np.random.randint(0, 2, n_samples)
    y_pred_proba_dummy = np.random.random(n_samples)
    
    # Initialize evaluator
    evaluator = BreastCancerModelEvaluator()
    
    try:
        # Basic evaluation
        basic_results = evaluator.basic_evaluation(y_dummy, y_pred_dummy, y_pred_proba_dummy)
        print("Basic Evaluation Results:")
        for key, value in basic_results.items():
            if key not in ['confusion_matrix', 'classification_report']:
                print(f"  {key}: {value:.4f}")
        
        # Generate summary
        summary = evaluator.generate_evaluation_summary({'basic_metrics': basic_results})
        print(f"\n{summary}")
        
    except Exception as e:
        print(f"Example failed: {str(e)}")

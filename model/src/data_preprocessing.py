# model/src/data_preprocessing.py
# Data preprocessing utilities for Breast Cancer Detection

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional
import logging
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BreastCancerDataPreprocessor:
    """Class for preprocessing breast cancer dataset"""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the data preprocessor
        
        Args:
            random_state (int): Random state for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_names = None
        self.target_name = None
        self.class_names = None
        
    def load_wisconsin_data(self, data_path: str) -> pd.DataFrame:
        """
        Load Wisconsin Breast Cancer dataset
        
        Args:
            data_path (str): Path to the dataset file
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        try:
            # Load dataset
            if data_path.endswith('.csv'):
                df = pd.read_csv(data_path)
            elif data_path.endswith('.data'):
                # Handle Wisconsin dataset format
                column_names = [
                    'id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
                    'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave points_mean',
                    'symmetry_mean', 'fractal_dimension_mean', 'radius_se', 'texture_se',
                    'perimeter_se', 'area_se', 'smoothness_se', 'compactness_se', 'concavity_se',
                    'concave points_se', 'symmetry_se', 'fractal_dimension_se', 'radius_worst',
                    'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
                    'compactness_worst', 'concavity_worst', 'concave points_worst',
                    'symmetry_worst', 'fractal_dimension_worst'
                ]
                df = pd.read_csv(data_path, header=None, names=column_names)
            else:
                raise ValueError("Unsupported file format. Please use .csv or .data files")
            
            logger.info(f"Dataset loaded successfully with shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by removing duplicates and handling missing values
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        try:
            # Remove ID column if present
            if 'id' in df.columns:
                df = df.drop('id', axis=1)
                logger.info("ID column removed")
            
            # Check for missing values
            missing_values = df.isnull().sum()
            if missing_values.sum() > 0:
                logger.info(f"Found missing values: {missing_values[missing_values > 0]}")
                
                # Separate features and target
                if self.target_name and self.target_name in df.columns:
                    features = df.drop(self.target_name, axis=1)
                    target = df[self.target_name]
                    
                    # Impute missing values in features
                    features_imputed = pd.DataFrame(
                        self.imputer.fit_transform(features),
                        columns=features.columns,
                        index=features.index
                    )
                    
                    # Combine back
                    df = pd.concat([features_imputed, target], axis=1)
                else:
                    # Impute all columns if target not specified
                    df = pd.DataFrame(
                        self.imputer.fit_transform(df),
                        columns=df.columns,
                        index=df.index
                    )
                
                logger.info("Missing values imputed using mean strategy")
            
            # Remove duplicate rows
            initial_shape = df.shape
            df = df.drop_duplicates()
            if df.shape[0] < initial_shape[0]:
                logger.info(f"Removed {initial_shape[0] - df.shape[0]} duplicate rows")
            
            # Check for infinite values
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            infinite_mask = np.isinf(df[numeric_columns])
            if infinite_mask.any().any():
                logger.warning("Found infinite values in numeric columns")
                df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
                df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())
                logger.info("Infinite values handled")
            
            logger.info(f"Data cleaning completed. Final shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error cleaning data: {str(e)}")
            raise
    
    def encode_labels(self, df: pd.DataFrame, target_column: str = 'diagnosis') -> pd.DataFrame:
        """
        Encode target labels
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_column (str): Name of target column
            
        Returns:
            pd.DataFrame: Dataframe with encoded labels
        """
        try:
            if target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found in dataframe")
            
            self.target_name = target_column
            
            # Encode labels
            df[target_column + '_encoded'] = self.label_encoder.fit_transform(df[target_column])
            self.class_names = list(self.label_encoder.classes_)
            
            logger.info(f"Labels encoded: {dict(enumerate(self.class_names))}")
            logger.info(f"Class distribution:\n{df[target_column].value_counts()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error encoding labels: {str(e)}")
            raise
    
    def prepare_features(self, df: pd.DataFrame, target_column: str = 'diagnosis') -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and target arrays
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_column (str): Name of target column
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Features and target arrays
        """
        try:
            # Get feature columns (all columns except target)
            feature_columns = [col for col in df.columns if col not in [target_column, target_column + '_encoded']]
            self.feature_names = feature_columns
            
            # Extract features and target
            X = df[feature_columns].values
            y = df[target_column + '_encoded'].values
            
            logger.info(f"Features prepared: {X.shape}")
            logger.info(f"Target prepared: {y.shape}")
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error preparing features: {str(e)}")
            raise
    
    def split_data(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2, 
                   stratify: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets
        
        Args:
            X (np.ndarray): Feature array
            y (np.ndarray): Target array
            test_size (float): Proportion of test set
            stratify (bool): Whether to stratify the split
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        try:
            stratify_param = y if stratify else None
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state,
                stratify=stratify_param
            )
            
            logger.info(f"Data split completed:")
            logger.info(f"  Train set: {X_train.shape}")
            logger.info(f"  Test set: {X_test.shape}")
            logger.info(f"  Train class distribution: {np.bincount(y_train)}")
            logger.info(f"  Test class distribution: {np.bincount(y_test)}")
            
            return X_train, X_test, y_train, y_test
            
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise
    
    def scale_features(self, X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale features using StandardScaler
        
        Args:
            X_train (np.ndarray): Training features
            X_test (np.ndarray): Test features
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Scaled features
        """
        try:
            # Fit scaler on training data
            X_train_scaled = self.scaler.fit_transform(X_train)
            
            # Transform test data
            X_test_scaled = self.scaler.transform(X_test)
            
            logger.info("Features scaled using StandardScaler")
            logger.info(f"  Train scaled: {X_train_scaled.shape}")
            logger.info(f"  Test scaled: {X_test_scaled.shape}")
            
            return X_train_scaled, X_test_scaled
            
        except Exception as e:
            logger.error(f"Error scaling features: {str(e)}")
            raise
    
    def handle_imbalance(self, X: np.ndarray, y: np.ndarray, method: str = 'upsample') -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance
        
        Args:
            X (np.ndarray): Feature array
            y (np.ndarray): Target array
            method (str): Method to handle imbalance ('upsample', 'downsample', 'smote')
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Balanced features and target
        """
        try:
            # Combine X and y for resampling
            data = np.column_stack([X, y])
            
            # Separate majority and minority classes
            majority_class = data[data[:, -1] == 0]
            minority_class = data[data[:, -1] == 1]
            
            logger.info(f"Original class distribution: {np.bincount(y.astype(int))}")
            
            if method == 'upsample':
                # Upsample minority class
                minority_upsampled = resample(
                    minority_class,
                    replace=True,
                    n_samples=len(majority_class),
                    random_state=self.random_state
                )
                balanced_data = np.vstack([majority_class, minority_upsampled])
                
            elif method == 'downsample':
                # Downsample majority class
                majority_downsampled = resample(
                    majority_class,
                    replace=False,
                    n_samples=len(minority_class),
                    random_state=self.random_state
                )
                balanced_data = np.vstack([majority_downsampled, minority_class])
                
            elif method == 'smote':
                try:
                    from imblearn.over_sampling import SMOTE
                    smote = SMOTE(random_state=self.random_state)
                    X_balanced, y_balanced = smote.fit_resample(X, y)
                    logger.info(f"SMOTE applied. New shape: {X_balanced.shape}")
                    return X_balanced, y_balanced
                except ImportError:
                    logger.warning("imbalanced-learn not installed. Using upsampling instead.")
                    return self.handle_imbalance(X, y, 'upsample')
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Split balanced data back into X and y
            X_balanced = balanced_data[:, :-1]
            y_balanced = balanced_data[:, -1].astype(int)
            
            logger.info(f"Balanced class distribution: {np.bincount(y_balanced)}")
            logger.info(f"Balanced dataset shape: {X_balanced.shape}")
            
            return X_balanced, y_balanced
            
        except Exception as e:
            logger.error(f"Error handling imbalance: {str(e)}")
            raise
    
    def preprocess_pipeline(self, data_path: str, target_column: str = 'diagnosis',
                          test_size: float = 0.2, handle_imbalance: bool = False,
                          imbalance_method: str = 'upsample') -> Dict[str, Any]:
        """
        Complete preprocessing pipeline
        
        Args:
            data_path (str): Path to dataset
            target_column (str): Name of target column
            test_size (float): Test set size
            handle_imbalance (bool): Whether to handle class imbalance
            imbalance_method (str): Method for handling imbalance
            
        Returns:
            Dict: Preprocessed data and preprocessing objects
        """
        try:
            logger.info("Starting preprocessing pipeline...")
            
            # Load data
            df = self.load_wisconsin_data(data_path)
            
            # Clean data
            df = self.clean_data(df)
            
            # Encode labels
            df = self.encode_labels(df, target_column)
            
            # Prepare features
            X, y = self.prepare_features(df, target_column)
            
            # Split data
            X_train, X_test, y_train, y_test = self.split_data(X, y, test_size)
            
            # Handle imbalance if requested
            if handle_imbalance:
                X_train, y_train = self.handle_imbalance(X_train, y_train, imbalance_method)
            
            # Scale features
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
            
            # Create preprocessing info
            preprocessing_info = {
                'feature_names': self.feature_names,
                'target_name': self.target_name,
                'class_names': self.class_names,
                'data_shape': {
                    'original': df.shape,
                    'train': X_train_scaled.shape,
                    'test': X_test_scaled.shape
                },
                'class_distribution': {
                    'original': dict(zip(self.class_names, np.bincount(y))),
                    'train': dict(zip(self.class_names, np.bincount(y_train))),
                    'test': dict(zip(self.class_names, np.bincount(y_test)))
                }
            }
            
            logger.info("Preprocessing pipeline completed successfully!")
            
            return {
                'X_train': X_train_scaled,
                'X_test': X_test_scaled,
                'y_train': y_train,
                'y_test': y_test,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'preprocessing_info': preprocessing_info
            }
            
        except Exception as e:
            logger.error(f"Error in preprocessing pipeline: {str(e)}")
            raise
    
    def save_preprocessing_info(self, filepath: str, preprocessing_info: Dict[str, Any]) -> None:
        """
        Save preprocessing information to JSON file
        
        Args:
            filepath (str): Path to save the information
            preprocessing_info (dict): Preprocessing information dictionary
        """
        try:
            # Convert numpy arrays to lists for JSON serialization
            info_copy = preprocessing_info.copy()
            info_copy['class_distribution'] = {
                key: {str(k): int(v) for k, v in value.items()}
                for key, value in info_copy['class_distribution'].items()
            }
            
            with open(filepath, 'w') as f:
                json.dump(info_copy, f, indent=2)
            
            logger.info(f"Preprocessing info saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving preprocessing info: {str(e)}")
            raise
    
    def load_preprocessing_info(self, filepath: str) -> Dict[str, Any]:
        """
        Load preprocessing information from JSON file
        
        Args:
            filepath (str): Path to the information file
            
        Returns:
            Dict: Preprocessing information
        """
        try:
            with open(filepath, 'r') as f:
                info = json.load(f)
            
            logger.info(f"Preprocessing info loaded from {filepath}")
            return info
            
        except Exception as e:
            logger.error(f"Error loading preprocessing info: {str(e)}")
            raise


def explore_dataset(df: pd.DataFrame, target_column: str = 'diagnosis') -> None:
    """
    Perform exploratory data analysis
    
    Args:
        df (pd.DataFrame): Dataset to explore
        target_column (str): Name of target column
    """
    try:
        print("=== Dataset Overview ===")
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nData types:\n{df.dtypes}")
        print(f"\nMissing values:\n{df.isnull().sum()}")
        print(f"\nDuplicate rows: {df.duplicated().sum()}")
        
        if target_column in df.columns:
            print(f"\n=== Target Distribution ===")
            print(df[target_column].value_counts())
            print(f"\nTarget proportions:\n{df[target_column].value_counts(normalize=True)}")
        
        print("\n=== Statistical Summary ===")
        print(df.describe())
        
        # Correlation matrix for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            print("\n=== Correlation Matrix (first 10 columns) ===")
            correlation_matrix = df[numeric_columns].corr()
            print(correlation_matrix.iloc[:10, :10])
        
    except Exception as e:
        logger.error(f"Error in dataset exploration: {str(e)}")


if __name__ == "__main__":
    # Example usage
    print("Breast Cancer Data Preprocessing Example")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = BreastCancerDataPreprocessor()
    
    # Example dataset path (you would replace this with actual path)
    data_path = "../data/wisconsin.data"
    
    try:
        # Run preprocessing pipeline
        results = preprocessor.preprocess_pipeline(
            data_path=data_path,
            target_column='diagnosis',
            test_size=0.2,
            handle_imbalance=True,
            imbalance_method='upsample'
        )
        
        print("\n=== Preprocessing Results ===")
        print(f"Training set shape: {results['X_train'].shape}")
        print(f"Test set shape: {results['X_test'].shape}")
        print(f"Feature names: {len(results['preprocessing_info']['feature_names'])} features")
        print(f"Class names: {results['preprocessing_info']['class_names']}")
        
        # Save preprocessing info
        preprocessor.save_preprocessing_info(
            "../saved_models/preprocessing_info.json",
            results['preprocessing_info']
        )
        
    except Exception as e:
        print(f"Example failed: {str(e)}")
        print("This is expected if the dataset file doesn't exist.")

"""
Example: AutoML Model Selection

This script demonstrates how to use the AI/ML Framework's AutoML module
for automated model selection and hyperparameter optimization.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

# Import framework modules
from ai_ml_framework.auto_ml import AutoMLSelector, HyperparameterOptimizer, ModelEvaluator
from ai_ml_framework.preprocessing import AutoPreprocessor

def create_classification_data():
    """Create sample classification dataset"""
    X, y = make_classification(n_samples=2000, n_features=25, n_informative=20, 
                              n_redundant=5, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

def create_regression_data():
    """Create sample regression dataset"""
    X, y = make_regression(n_samples=2000, n_features=20, n_informative=15, 
                           noise=0.1, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

def classification_example():
    """Classification example"""
    print("\n=== Classification Example ===")
    
    # Create and prepare data
    df = create_classification_data()
    preprocessor = AutoPreprocessor(target_column='target')
    X_processed, y_processed = preprocessor.fit_transform(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_processed, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Initialize AutoML selector
    automl = AutoMLSelector(problem_type='classification')
    
    # Auto-select models
    print("\n1. Auto-selecting models...")
    models = automl.auto_select_models(X_train, y_train)
    
    print(f"   Selected {len(models)} models:")
    for name, model in models.items():
        print(f"   - {name}")
    
    # Evaluate models
    print("\n2. Evaluating models...")
    evaluator = ModelEvaluator(problem_type='classification')
    results = evaluator.evaluate_models(models, X_test, y_test)
    
    print("\n   Model Performance:")
    for model_name, metrics in results.items():
        accuracy = metrics.get('accuracy', 0)
        f1 = metrics.get('f1', 0)
        print(f"   {model_name}: Accuracy={accuracy:.3f}, F1={f1:.3f}")
    
    # Get best model
    best_model_name = max(results.keys(), key=lambda x: results[x].get('accuracy', 0))
    best_model = models[best_model_name]
    print(f"\n   Best model: {best_model_name}")
    
    # Hyperparameter optimization
    print("\n3. Optimizing hyperparameters...")
    optimizer = HyperparameterOptimizer(problem_type='classification')
    
    # Optimize best model
    optimized_model, best_params = optimizer.optimize_model(
        best_model, X_train, y_train, n_trials=20
    )
    
    print(f"   Best parameters: {best_params}")
    
    # Evaluate optimized model
    optimized_results = evaluator.evaluate_single_model(optimized_model, X_test, y_test)
    print(f"   Optimized performance: Accuracy={optimized_results.get('accuracy', 0):.3f}")
    
    return best_model, optimized_model, results

def regression_example():
    """Regression example"""
    print("\n=== Regression Example ===")
    
    # Create and prepare data
    df = create_regression_data()
    preprocessor = AutoPreprocessor(target_column='target')
    X_processed, y_processed = preprocessor.fit_transform(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_processed, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Initialize AutoML selector
    automl = AutoMLSelector(problem_type='regression')
    
    # Auto-select models
    print("\n1. Auto-selecting models...")
    models = automl.auto_select_models(X_train, y_train)
    
    print(f"   Selected {len(models)} models:")
    for name, model in models.items():
        print(f"   - {name}")
    
    # Evaluate models
    print("\n2. Evaluating models...")
    evaluator = ModelEvaluator(problem_type='regression')
    results = evaluator.evaluate_models(models, X_test, y_test)
    
    print("\n   Model Performance:")
    for model_name, metrics in results.items():
        r2 = metrics.get('r2', 0)
        rmse = metrics.get('rmse', 0)
        print(f"   {model_name}: R²={r2:.3f}, RMSE={rmse:.3f}")
    
    # Get best model
    best_model_name = max(results.keys(), key=lambda x: results[x].get('r2', 0))
    best_model = models[best_model_name]
    print(f"\n   Best model: {best_model_name}")
    
    return best_model, results

def main():
    """Main AutoML example"""
    print("=== AI/ML Framework - AutoML Example ===")
    
    # Classification example
    classification_best_model, optimized_model, classification_results = classification_example()
    
    # Regression example
    regression_best_model, regression_results = regression_example()
    
    print("\n=== Summary ===")
    print(f"Classification best model: {classification_best_model.__class__.__name__}")
    print(f"Regression best model: {regression_best_model.__class__.__name__}")
    print("\nAutoML example completed successfully!")

if __name__ == "__main__":
    main()

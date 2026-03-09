"""
Example: Pipeline Creation and Management

This script demonstrates how to use the AI/ML Framework's pipeline module
for automated scikit-learn pipeline creation and management.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

# Import framework modules
from ai_ml_framework.pipeline import PipelineCreator, PipelineManager
from ai_ml_framework.preprocessing import AutoPreprocessor
from ai_ml_framework.auto_ml import AutoMLSelector

def create_sample_data():
    """Create sample dataset with mixed feature types"""
    # Generate numerical features
    X, y = make_classification(n_samples=2000, n_features=15, n_informative=12, 
                              n_redundant=3, random_state=42)
    
    # Create DataFrame
    feature_names = [f'num_feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add categorical features
    df['category_A'] = np.random.choice(['Type1', 'Type2', 'Type3'], size=len(df))
    df['category_B'] = np.random.choice(['X', 'Y', 'Z'], size=len(df))
    
    # Add missing values
    df.loc[np.random.choice(df.index, 100), 'num_feature_0'] = np.nan
    df.loc[np.random.choice(df.index, 50), 'category_A'] = np.nan
    
    return df

def basic_pipeline_example():
    """Basic pipeline creation example"""
    print("\n=== Basic Pipeline Creation Example ===")
    
    # Create sample data
    df = create_sample_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Feature types: {df.dtypes.value_counts()}")
    
    # Initialize pipeline creator
    pipeline_creator = PipelineCreator()
    
    # Create automatic pipeline
    print("\n1. Creating automatic pipeline...")
    pipeline = pipeline_creator.create_auto_pipeline(
        df, target_column='target', problem_type='classification'
    )
    
    print(f"Pipeline created with {len(pipeline.steps)} steps:")
    for name, step in pipeline.steps:
        print(f"   - {name}: {step.__class__.__name__}")
    
    # Fit and evaluate pipeline
    print("\n2. Fitting and evaluating pipeline...")
    
    # Split data
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Fit pipeline
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    train_score = pipeline.score(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)
    
    print(f"   Training accuracy: {train_score:.3f}")
    print(f"   Test accuracy: {test_score:.3f}")
    
    # Make predictions
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Probabilities shape: {probabilities.shape}")
    
    return pipeline

def custom_pipeline_example():
    """Custom pipeline creation example"""
    print("\n=== Custom Pipeline Creation Example ===")
    
    # Create sample data
    df = create_sample_data()
    
    # Initialize pipeline creator
    pipeline_creator = PipelineCreator()
    
    # Create custom pipeline configuration
    print("1. Creating custom pipeline...")
    
    config = {
        'preprocessing': {
            'numeric_features': {
                'imputation': 'median',
                'scaling': 'standard'
            },
            'categorical_features': {
                'encoding': 'onehot',
                'handle_unknown': 'ignore'
            }
        },
        'feature_selection': {
            'method': 'selectkbest',
            'k': 10
        },
        'dimensionality_reduction': {
            'method': 'pca',
            'n_components': 0.95
        },
        'model': {
            'type': 'random_forest',
            'n_estimators': 100,
            'max_depth': 10
        }
    }
    
    pipeline = pipeline_creator.create_custom_pipeline(
        df, target_column='target', config=config
    )
    
    print(f"Custom pipeline created with {len(pipeline.steps)} steps:")
    for name, step in pipeline.steps:
        print(f"   - {name}: {step.__class__.__name__}")
    
    # Fit and evaluate
    print("\n2. Fitting and evaluating custom pipeline...")
    
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline.fit(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)
    
    print(f"   Test accuracy: {test_score:.3f}")
    
    return pipeline

def pipeline_comparison_example():
    """Pipeline comparison example"""
    print("\n=== Pipeline Comparison Example ===")
    
    # Create sample data
    df = create_sample_data()
    
    # Initialize pipeline creator
    pipeline_creator = PipelineCreator()
    
    # Create multiple pipelines
    print("1. Creating multiple pipelines...")
    
    pipelines = {}
    
    # Pipeline 1: Simple preprocessing + Random Forest
    config1 = {
        'preprocessing': {
            'numeric_features': {'imputation': 'mean', 'scaling': 'standard'},
            'categorical_features': {'encoding': 'onehot'}
        },
        'model': {'type': 'random_forest', 'n_estimators': 100}
    }
    pipelines['simple_rf'] = pipeline_creator.create_custom_pipeline(
        df, 'target', config1
    )
    
    # Pipeline 2: Advanced preprocessing + Gradient Boosting
    config2 = {
        'preprocessing': {
            'numeric_features': {'imputation': 'median', 'scaling': 'robust'},
            'categorical_features': {'encoding': 'target'}
        },
        'feature_selection': {'method': 'selectkbest', 'k': 15},
        'model': {'type': 'gradient_boosting', 'n_estimators': 100}
    }
    pipelines['advanced_gb'] = pipeline_creator.create_custom_pipeline(
        df, 'target', config2
    )
    
    # Pipeline 3: Full pipeline with dimensionality reduction
    config3 = {
        'preprocessing': {
            'numeric_features': {'imputation': 'knn', 'scaling': 'minmax'},
            'categorical_features': {'encoding': 'onehot'}
        },
        'feature_selection': {'method': 'rfe', 'estimator': 'random_forest'},
        'dimensionality_reduction': {'method': 'pca', 'n_components': 10},
        'model': {'type': 'logistic_regression'}
    }
    pipelines['full_lr'] = pipeline_creator.create_custom_pipeline(
        df, 'target', config3
    )
    
    print(f"Created {len(pipelines)} pipelines")
    
    # Compare pipelines
    print("\n2. Comparing pipeline performance...")
    
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    results = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        train_score = pipeline.score(X_train, y_train)
        test_score = pipeline.score(X_test, y_test)
        
        results[name] = {
            'train_score': train_score,
            'test_score': test_score,
            'overfitting': train_score - test_score
        }
        
        print(f"   {name}:")
        print(f"     Train: {train_score:.3f}, Test: {test_score:.3f}")
        print(f"     Overfitting: {train_score - test_score:.3f}")
    
    # Find best pipeline
    best_pipeline = max(results.keys(), key=lambda x: results[x]['test_score'])
    print(f"\n   Best pipeline: {best_pipeline}")
    
    return pipelines, results

def pipeline_management_example():
    """Pipeline management example"""
    print("\n=== Pipeline Management Example ===")
    
    # Initialize pipeline manager
    manager = PipelineManager()
    
    # Create a pipeline
    df = create_sample_data()
    pipeline_creator = PipelineCreator()
    pipeline = pipeline_creator.create_auto_pipeline(df, 'target')
    
    # Register pipeline
    print("1. Registering pipeline...")
    pipeline_id = manager.register_pipeline(
        pipeline_id="demo_pipeline_v1",
        name="Demo Classification Pipeline",
        config={"type": "classification", "auto_created": True},
        pipeline_object=pipeline,
        metrics={"accuracy": 0.85, "f1": 0.83}
    )
    
    print(f"   Pipeline registered with ID: {pipeline_id}")
    
    # Create experiment
    print("\n2. Creating experiment...")
    experiment_id = manager.create_experiment(
        name="Pipeline Experiment",
        description="Testing pipeline performance",
        pipeline_id=pipeline_id,
        config={"test_split": 0.2, "random_state": 42},
        tags=["demo", "classification"]
    )
    
    print(f"   Experiment created with ID: {experiment_id}")
    
    # Simulate experiment results
    experiment_metrics = {
        "accuracy": 0.87,
        "precision": 0.86,
        "recall": 0.88,
        "f1": 0.87,
        "training_time": 45.2,
        "inference_time": 0.012
    }
    
    artifacts = {
        "model": "demo_pipeline_v1.pkl",
        "confusion_matrix": "confusion_matrix.png",
        "feature_importance": "feature_importance.png"
    }
    
    # Complete experiment
    print("\n3. Completing experiment...")
    manager.complete_experiment(
        experiment_id=experiment_id,
        metrics=experiment_metrics,
        artifacts=artifacts
    )
    
    print(f"   Experiment {experiment_id} completed")
    
    # List experiments
    print("\n4. Listing experiments...")
    experiments = manager.list_experiments()
    print(f"   Total experiments: {len(experiments)}")
    
    for exp in experiments[:3]:  # Show first 3
        print(f"   - {exp['name']}: {exp['status']} ({exp['created_at']})")
    
    # Get workspace summary
    print("\n5. Getting workspace summary...")
    summary = manager.get_workspace_summary()
    print(f"   Pipelines: {summary['pipeline_count']}")
    print(f"   Experiments: {summary['experiment_count']}")
    print(f"   Deployments: {summary['deployment_count']}")
    
    return manager, experiment_id

def main():
    """Main pipeline example"""
    print("=== AI/ML Framework - Pipeline Example ===")
    
    try:
        # Basic pipeline example
        basic_pipeline = basic_pipeline_example()
        
        # Custom pipeline example
        custom_pipeline = custom_pipeline_example()
        
        # Pipeline comparison example
        pipelines, results = pipeline_comparison_example()
        
        # Pipeline management example
        manager, experiment_id = pipeline_management_example()
        
        print("\n=== Summary ===")
        print("Successfully demonstrated:")
        print("  - Automatic pipeline creation")
        print("  - Custom pipeline configuration")
        print("  - Pipeline comparison")
        print("  - Pipeline management and experiment tracking")
        print("\nPipeline example completed successfully!")
        
    except Exception as e:
        print(f"Error in pipeline example: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

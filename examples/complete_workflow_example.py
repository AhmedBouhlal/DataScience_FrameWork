"""
Example: Complete ML Workflow

This script demonstrates a complete end-to-end ML workflow using the AI/ML Framework
including data preprocessing, model training, evaluation, and deployment.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')

# Import all framework modules
from ai_ml_framework.preprocessing import DataAnalyzer, AutoPreprocessor, PreprocessingRecommender
from ai_ml_framework.auto_ml import AutoMLSelector, HyperparameterOptimizer, ModelEvaluator
from ai_ml_framework.pipeline import PipelineCreator, PipelineManager
from ai_ml_framework.api import APIGenerator
from ai_ml_framework.utils import AIRecommendationsEngine
from ai_ml_framework.experiments import ExperimentTracker

def load_and_analyze_data():
    """Load and analyze sample dataset"""
    print("=== Step 1: Data Loading and Analysis ===")
    
    # Generate sample dataset
    print("1. Generating sample dataset...")
    X, y = make_classification(
        n_samples=5000, 
        n_features=30, 
        n_informative=25, 
        n_redundant=5,
        n_clusters_per_class=2,
        random_state=42
    )
    
    # Create DataFrame with mixed feature types
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add categorical features
    df['category_A'] = np.random.choice(['Type1', 'Type2', 'Type3', 'Type4'], size=len(df))
    df['category_B'] = np.random.choice(['X', 'Y', 'Z'], size=len(df))
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[missing_indices[:len(missing_indices)//2], 'feature_0'] = np.nan
    df.loc[missing_indices[len(missing_indices)//2:], 'category_A'] = np.nan
    
    print(f"   Dataset shape: {df.shape}")
    print(f"   Target distribution: {df['target'].value_counts().to_dict()}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    
    # Analyze dataset
    print("\n2. Analyzing dataset characteristics...")
    analyzer = DataAnalyzer()
    analysis = analyzer.analyze_dataset(df, target_column='target')
    
    print(f"   Data quality score: {analysis['data_quality_score']:.2f}")
    print(f"   Numerical features: {len(analysis['feature_types']['numerical'])}")
    print(f"   Categorical features: {len(analysis['feature_types']['categorical'])}")
    
    return df, analysis

def get_ai_recommendations(df, analysis):
    """Get AI-powered recommendations"""
    print("\n=== Step 2: AI Recommendations ===")
    
    # Initialize recommendations engine
    recommender = AIRecommendationsEngine()
    
    # Generate comprehensive recommendations
    print("1. Generating AI recommendations...")
    report = recommender.generate_comprehensive_report(
        df=df,
        target_column='target'
    )
    
    print(f"   Problem type: {report.problem_type}")
    print(f"   Total recommendations: {len(report.recommendations)}")
    print(f"   Confidence score: {report.confidence_score:.2f}")
    
    print("\n2. Top recommendations:")
    for i, rec in enumerate(report.recommendations[:5]):
        print(f"   {i+1}. [{rec.priority.upper()}] {rec.title}")
        print(f"      {rec.description}")
        print(f"      Expected: {rec.expected_improvement}")
    
    print(f"\n3. Action items:")
    for item in report.action_items:
        print(f"   - {item}")
    
    return report

def preprocess_data(df):
    """Preprocess the data"""
    print("\n=== Step 3: Data Preprocessing ===")
    
    print("1. Applying automated preprocessing...")
    preprocessor = AutoPreprocessor(target_column='target')
    
    # Fit and transform
    X_processed, y_processed = preprocessor.fit_transform(df)
    
    print(f"   Original features: {df.shape[1] - 1}")
    print(f"   Processed features: {X_processed.shape[1]}")
    print(f"   Samples: {X_processed.shape[0]}")
    
    # Show preprocessing steps
    print("\n2. Preprocessing steps applied:")
    steps = preprocessor.get_preprocessing_steps()
    for step in steps:
        print(f"   - {step}")
    
    return X_processed, y_processed, preprocessor

def train_and_select_models(X, y):
    """Train and select best models"""
    print("\n=== Step 4: Model Training and Selection ===")
    
    # Initialize AutoML selector
    print("1. Auto-selecting models...")
    automl = AutoMLSelector(problem_type='classification')
    
    # Auto-select models
    models = automl.auto_select_models(X, y)
    print(f"   Selected {len(models)} models")
    
    # Evaluate models
    print("\n2. Evaluating models...")
    evaluator = ModelEvaluator(problem_type='classification')
    results = evaluator.evaluate_models(models, X, y, cv=5)
    
    print("   Model performance:")
    for model_name, metrics in results.items():
        accuracy = metrics.get('accuracy', 0)
        std = metrics.get('accuracy_std', 0)
        print(f"   {model_name}: {accuracy:.3f} (±{std:.3f})")
    
    # Get best model
    best_model_name = max(results.keys(), key=lambda x: results[x].get('accuracy', 0))
    best_model = models[best_model_name]
    best_score = results[best_model_name]['accuracy']
    
    print(f"\n3. Best model: {best_model_name} (accuracy: {best_score:.3f})")
    
    # Hyperparameter optimization
    print("\n4. Optimizing hyperparameters...")
    optimizer = HyperparameterOptimizer(problem_type='classification')
    
    optimized_model, best_params = optimizer.optimize_model(
        best_model, X, y, n_trials=30
    )
    
    print(f"   Best parameters: {best_params}")
    
    # Evaluate optimized model
    optimized_results = evaluator.evaluate_single_model(optimized_model, X, y)
    optimized_score = optimized_results['accuracy']
    
    print(f"   Optimized accuracy: {optimized_score:.3f}")
    print(f"   Improvement: {optimized_score - best_score:+.3f}")
    
    return optimized_model, best_model_name, optimized_results

def create_pipeline(df, model):
    """Create and save pipeline"""
    print("\n=== Step 5: Pipeline Creation ===")
    
    # Initialize pipeline creator
    pipeline_creator = PipelineCreator()
    
    # Create automatic pipeline
    print("1. Creating automatic pipeline...")
    pipeline = pipeline_creator.create_auto_pipeline(
        df, target_column='target', model=model
    )
    
    print(f"   Pipeline created with {len(pipeline.steps)} steps")
    for name, step in pipeline.steps:
        print(f"   - {name}: {step.__class__.__name__}")
    
    # Initialize pipeline manager
    print("\n2. Managing pipeline...")
    manager = PipelineManager()
    
    # Register pipeline
    pipeline_id = manager.register_pipeline(
        pipeline_id="complete_workflow_pipeline",
        name="Complete ML Workflow Pipeline",
        config={
            "problem_type": "classification",
            "auto_created": True,
            "optimized": True
        },
        pipeline_object=pipeline,
        metrics={"accuracy": optimized_results['accuracy']}
    )
    
    print(f"   Pipeline registered: {pipeline_id}")
    
    return pipeline, manager, pipeline_id

def track_experiments(manager, pipeline_id, results):
    """Track experiments"""
    print("\n=== Step 6: Experiment Tracking ===")
    
    # Initialize experiment tracker
    tracker = ExperimentTracker(backend="local")
    
    # Start experiment
    print("1. Starting experiment tracking...")
    run_id = tracker.start_run(
        run_name="complete_workflow_experiment",
        tags=["classification", "automl", "complete_workflow"]
    )
    
    # Log parameters
    print("2. Logging parameters...")
    tracker.log_params({
        "dataset_size": 5000,
        "n_features": 30,
        "problem_type": "classification",
        "model_type": "optimized_classifier"
    })
    
    # Log metrics
    print("3. Logging metrics...")
    tracker.log_metrics(results)
    
    # Log pipeline
    print("4. Logging pipeline...")
    tracker.log_model(pipeline, "complete_workflow_pipeline")
    
    # End experiment
    print("5. Completing experiment...")
    tracker.end_run()
    
    print(f"   Experiment completed: {run_id}")
    
    return tracker, run_id

def generate_api(pipeline):
    """Generate REST API"""
    print("\n=== Step 7: API Generation ===")
    
    # Save pipeline for API
    import joblib
    joblib.dump(pipeline, 'complete_workflow_pipeline.pkl')
    
    # Create metadata
    metadata = {
        'feature_names': [f'feature_{i}' for i in range(30)] + ['category_A', 'category_B'],
        'target_name': 'target',
        'problem_type': 'classification',
        'performance_metrics': results
    }
    
    import json
    with open('complete_workflow_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Generate API
    print("1. Generating REST API...")
    api_generator = APIGenerator(
        model_path='complete_workflow_pipeline.pkl',
        model_id='complete_workflow_model'
    )
    
    app = api_generator.generate_api(
        title="Complete ML Workflow API",
        description="Auto-generated API from complete ML workflow",
        version="1.0.0"
    )
    
    # Generate deployment files
    print("2. Generating deployment files...")
    api_generator.generate_requirements('api_requirements.txt')
    api_generator.generate_main_script('api_main.py')
    api_generator.generate_dockerfile('api_Dockerfile')
    
    print("   API files generated:")
    print("   - api_requirements.txt")
    print("   - api_main.py")
    print("   - api_Dockerfile")
    
    return api_generator

def create_visualization(df, results):
    """Create visualizations"""
    print("\n=== Step 8: Visualization ===")
    
    try:
        from ai_ml_framework.visualization import MLVisualizer
        
        # Initialize visualizer
        visualizer = MLVisualizer()
        
        # Data overview
        print("1. Creating data overview...")
        visualizer.plot_data_overview(df, save_path='data_overview.png')
        
        # Model comparison (if multiple models)
        if isinstance(results, dict):
            print("2. Creating model performance visualization...")
            visualizer.plot_model_comparison(
                {'complete_workflow_model': results},
                metric='accuracy',
                save_path='model_performance.png'
            )
        
        print("   Visualizations saved:")
        print("   - data_overview.png")
        print("   - model_performance.png")
        
    except ImportError:
        print("   Visualization module requires matplotlib/plotly")
        print("   Install with: pip install matplotlib plotly seaborn")

def generate_summary_report(df, analysis, report, results):
    """Generate final summary report"""
    print("\n=== Step 9: Summary Report ===")
    
    summary = {
        "workflow_summary": {
            "dataset_info": {
                "shape": df.shape,
                "target_distribution": df['target'].value_counts().to_dict(),
                "data_quality_score": analysis['data_quality_score']
            },
            "recommendations_summary": {
                "total_recommendations": len(report.recommendations),
                "high_priority": len([r for r in report.recommendations if r.priority == 'high']),
                "confidence_score": report.confidence_score
            },
            "model_performance": results,
            "workflow_steps": [
                "Data loading and analysis",
                "AI recommendations",
                "Data preprocessing",
                "Model training and selection",
                "Pipeline creation",
                "Experiment tracking",
                "API generation",
                "Visualization"
            ]
        },
        "generated_files": [
            "complete_workflow_pipeline.pkl",
            "complete_workflow_metadata.json",
            "api_requirements.txt",
            "api_main.py",
            "api_Dockerfile",
            "data_overview.png",
            "model_performance.png"
        ],
        "next_steps": [
            "Test the API locally with python api_main.py",
            "Deploy using Docker: docker build -t ml-api .",
            "Run container: docker run -p 8000:8000 ml-api",
            "Visit API docs at http://localhost:8000/docs"
        ]
    }
    
    # Save summary report
    import json
    with open('workflow_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("1. Summary report generated: workflow_summary.json")
    
    print("\n2. Workflow Summary:")
    print(f"   Dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"   Data quality: {analysis['data_quality_score']:.2f}/100")
    print(f"   Recommendations: {len(report.recommendations)} generated")
    print(f"   Model accuracy: {results.get('accuracy', 0):.3f}")
    print(f"   Files generated: {len(summary['generated_files'])}")
    
    return summary

def main():
    """Complete ML workflow"""
    print("=== AI/ML Framework - Complete Workflow Example ===")
    print("This example demonstrates a full end-to-end ML workflow")
    print("including data analysis, preprocessing, model training, and deployment\n")
    
    try:
        # Step 1: Load and analyze data
        df, analysis = load_and_analyze_data()
        
        # Step 2: Get AI recommendations
        report = get_ai_recommendations(df, analysis)
        
        # Step 3: Preprocess data
        X_processed, y_processed, preprocessor = preprocess_data(df)
        
        # Step 4: Train and select models
        optimized_model, model_name, results = train_and_select_models(X_processed, y_processed)
        
        # Step 5: Create pipeline
        pipeline, manager, pipeline_id = create_pipeline(df, optimized_model)
        
        # Step 6: Track experiments
        tracker, run_id = track_experiments(manager, pipeline_id, results)
        
        # Step 7: Generate API
        api_generator = generate_api(pipeline)
        
        # Step 8: Create visualizations
        create_visualization(df, results)
        
        # Step 9: Generate summary report
        summary = generate_summary_report(df, analysis, report, results)
        
        print("\n" + "="*60)
        print("🎉 COMPLETE WORKFLOW FINISHED SUCCESSFULLY! 🎉")
        print("="*60)
        print("\nWhat was accomplished:")
        print("✅ Data analysis and quality assessment")
        print("✅ AI-powered recommendations")
        print("✅ Automated data preprocessing")
        print("✅ AutoML model selection and optimization")
        print("✅ Pipeline creation and management")
        print("✅ Experiment tracking")
        print("✅ REST API generation")
        print("✅ Visualization and reporting")
        
        print(f"\nTo run your generated API:")
        print("  python api_main.py")
        print("  # Then visit: http://localhost:8000/docs")
        
        print(f"\nTo deploy with Docker:")
        print("  docker build -f api_Dockerfile -t ml-api .")
        print("  docker run -p 8000:8000 ml-api")
        
    except Exception as e:
        print(f"\n❌ Error in workflow: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

"""
Example: Data Preprocessing

This script demonstrates how to use the AI/ML Framework's preprocessing module
for automated data analysis and preprocessing.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression

# Import framework modules
from ai_ml_framework.preprocessing import DataAnalyzer, AutoPreprocessor, PreprocessingRecommender

def create_sample_data():
    """Create sample dataset for demonstration"""
    # Classification dataset
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, 
                              n_redundant=5, random_state=42)
    
    # Create DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add some missing values
    df.loc[np.random.choice(df.index, 50), 'feature_0'] = np.nan
    df.loc[np.random.choice(df.index, 30), 'feature_1'] = np.nan
    
    # Add categorical feature
    df['category'] = np.random.choice(['A', 'B', 'C'], size=len(df))
    
    return df

def main():
    """Main preprocessing example"""
    print("=== AI/ML Framework - Data Preprocessing Example ===\n")
    
    # Create sample data
    df = create_sample_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution: {df['target'].value_counts().to_dict()}\n")
    
    # Initialize analyzer
    analyzer = DataAnalyzer()
    
    # Analyze dataset
    print("1. Analyzing dataset...")
    analysis = analyzer.analyze_dataset(df, target_column='target')
    
    print(f"   Data quality score: {analysis['data_quality_score']:.2f}")
    print(f"   Missing values: {analysis['missing_values_summary']}")
    print(f"   Feature types: {analysis['feature_types']}\n")
    
    # Get preprocessing recommendations
    print("2. Getting preprocessing recommendations...")
    recommender = PreprocessingRecommender()
    recommendations = recommender.get_recommendations(df, target_column='target')
    
    for rec in recommendations[:3]:  # Show top 3
        print(f"   - {rec['action']}: {rec['reasoning']}")
    print()
    
    # Apply automated preprocessing
    print("3. Applying automated preprocessing...")
    preprocessor = AutoPreprocessor(target_column='target')
    
    # Fit and transform data
    X_processed, y_processed = preprocessor.fit_transform(df)
    
    print(f"   Original shape: {df.shape}")
    print(f"   Processed shape: {X_processed.shape}")
    print(f"   Features used: {preprocessor.get_feature_names()[:5]}...\n")
    
    # Show preprocessing steps applied
    print("4. Preprocessing steps applied:")
    for step in preprocessor.get_preprocessing_steps():
        print(f"   - {step}")
    
    print("\nPreprocessing example completed successfully!")

if __name__ == "__main__":
    main()

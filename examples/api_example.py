"""
Example: REST API Generation and Deployment

This script demonstrates how to use the AI/ML Framework's API module
for automatic REST API generation and deployment.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Import framework modules
from ai_ml_framework.api import APIGenerator, APIDeployment
from ai_ml_framework.preprocessing import AutoPreprocessor

def create_and_train_model():
    """Create and train a sample model"""
    print("1. Creating and training sample model...")
    
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, 
                              n_redundant=5, random_state=42)
    
    # Create DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Preprocess data
    preprocessor = AutoPreprocessor(target_column='target')
    X_processed, y_processed = preprocessor.fit_transform(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_processed, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    accuracy = model.score(X_test, y_test)
    print(f"   Model accuracy: {accuracy:.3f}")
    
    # Save model and metadata
    joblib.dump(model, 'sample_model.pkl')
    
    metadata = {
        'feature_names': preprocessor.get_feature_names(),
        'target_name': 'target',
        'problem_type': 'classification',
        'performance_metrics': {'accuracy': accuracy}
    }
    
    import json
    with open('sample_model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("   Model saved to sample_model.pkl")
    print("   Metadata saved to sample_model_metadata.json")
    
    return model, metadata, preprocessor

def api_generation_example():
    """API generation example"""
    print("\n=== API Generation Example ===")
    
    # Create and train model
    model, metadata, preprocessor = create_and_train_model()
    
    # Initialize API generator
    print("\n2. Initializing API generator...")
    api_generator = APIGenerator(
        model_path='sample_model.pkl',
        model_id='classification_model_v1'
    )
    
    # Generate FastAPI application
    print("3. Generating FastAPI application...")
    app = api_generator.generate_api(
        title="Classification Model API",
        description="Auto-generated API for classification model",
        version="1.0.0"
    )
    
    print("   FastAPI application generated successfully")
    
    # Generate deployment files
    print("\n4. Generating deployment files...")
    
    # Generate requirements.txt
    api_generator.generate_requirements('requirements.txt')
    print("   Requirements saved to requirements.txt")
    
    # Generate main.py
    api_generator.generate_main_script('main.py')
    print("   Main script saved to main.py")
    
    # Generate Dockerfile
    api_generator.generate_dockerfile('Dockerfile')
    print("   Dockerfile saved to Dockerfile")
    
    # Generate test suite
    api_generator.generate_test_suite('test_api.py')
    print("   Test suite saved to test_api.py")
    
    # Save OpenAPI specification
    api_generator.save_api_spec('openapi_spec.json')
    print("   OpenAPI spec saved to openapi_spec.json")
    
    # Get API summary
    print("\n5. API Summary:")
    summary = api_generator.get_api_summary()
    print(f"   Model ID: {summary['model_id']}")
    print(f"   Model Type: {summary['model_type']}")
    print(f"   Problem Type: {summary['problem_type']}")
    print(f"   Features: {len(summary['features'])}")
    print(f"   Endpoints: {len(summary['endpoints'])}")
    
    return api_generator, app

def local_testing_example(api_generator):
    """Local testing example"""
    print("\n=== Local Testing Example ===")
    
    # Create test client
    print("1. Creating test client...")
    test_client = api_generator.create_test_client()
    
    # Test health endpoint
    print("2. Testing health endpoint...")
    response = test_client.get("/health")
    print(f"   Health check status: {response.status_code}")
    if response.status_code == 200:
        print(f"   Response: {response.json()}")
    
    # Test info endpoint
    print("\n3. Testing info endpoint...")
    response = test_client.get("/info")
    print(f"   Info endpoint status: {response.status_code}")
    if response.status_code == 200:
        info = response.json()
        print(f"   Model ID: {info['model_id']}")
        print(f"   Model Type: {info['model_type']}")
    
    # Test prediction endpoint
    print("\n4. Testing prediction endpoint...")
    
    # Create sample input data
    sample_data = {
        "data": {
            "feature_0": 1.5,
            "feature_1": -0.8,
            "feature_2": 2.1,
            "feature_3": 0.3,
            "feature_4": -1.2,
            "feature_5": 0.7,
            "feature_6": 1.1,
            "feature_7": -0.5,
            "feature_8": 0.9,
            "feature_9": -0.3,
            "feature_10": 1.8,
            "feature_11": -0.7,
            "feature_12": 0.4,
            "feature_13": 1.2,
            "feature_14": -0.9,
            "feature_15": 0.6,
            "feature_16": 1.4,
            "feature_17": -0.2,
            "feature_18": 0.8,
            "feature_19": -0.6
        },
        "return_proba": True
    }
    
    response = test_client.post("/predict", json=sample_data)
    print(f"   Prediction endpoint status: {response.status_code}")
    if response.status_code == 200:
        prediction = response.json()
        print(f"   Prediction: {prediction['predictions']}")
        print(f"   Probabilities: {prediction['probabilities']}")
    
    # Test batch prediction
    print("\n5. Testing batch prediction...")
    
    batch_data = {
        "data": [
            {f"feature_{i}": np.random.randn() for i in range(20)},
            {f"feature_{i}": np.random.randn() for i in range(20)},
            {f"feature_{i}": np.random.randn() for i in range(20)}
        ],
        "return_proba": True
    }
    
    response = test_client.post("/predict/batch", json=batch_data)
    print(f"   Batch prediction status: {response.status_code}")
    if response.status_code == 200:
        batch_prediction = response.json()
        print(f"   Batch predictions: {len(batch_prediction['predictions'])} samples")
    
    print("\nLocal testing completed!")

def deployment_example(api_generator):
    """Deployment example"""
    print("\n=== Deployment Example ===")
    
    # Initialize deployment manager
    print("1. Initializing deployment manager...")
    deployment_manager = APIDeployment(api_generator)
    
    # Docker deployment
    print("\n2. Docker deployment...")
    from ai_ml_framework.api.deployment import DeploymentConfig
    
    docker_config = DeploymentConfig(
        name="ml-api-docker",
        environment="development",
        enable_auth=False,
        enable_rate_limiting=True,
        rate_limit_per_minute=60,
        enable_monitoring=True,
        port=8000
    )
    
    docker_result = deployment_manager.deploy_docker(docker_config)
    print(f"   Docker deployment status: {docker_result['status']}")
    if docker_result['status'] == 'running':
        print(f"   Container ID: {docker_result['container_id']}")
        print(f"   URL: {docker_result['url']}")
    
    # Kubernetes deployment (simulation)
    print("\n3. Kubernetes deployment (simulation)...")
    k8s_config = DeploymentConfig(
        name="ml-api-k8s",
        environment="staging",
        enable_auth=True,
        api_key="demo-api-key-12345",
        enable_monitoring=True,
        replicas=2,
        port=8000,
        domain="ml-api.example.com"
    )
    
    k8s_result = deployment_manager.deploy_kubernetes(k8s_config)
    print(f"   Kubernetes deployment status: {k8s_result['status']}")
    print(f"   Instructions: {k8s_result.get('instructions', [])}")
    
    # Cloud deployment (AWS simulation)
    print("\n4. Cloud deployment (AWS simulation)...")
    aws_config = DeploymentConfig(
        name="ml-api-aws",
        environment="production",
        enable_auth=True,
        api_key="prod-api-key-67890",
        enable_rate_limiting=True,
        rate_limit_per_minute=100,
        enable_monitoring=True,
        replicas=3,
        port=8000
    )
    
    aws_result = deployment_manager.deploy_cloud(aws_config, platform="aws")
    print(f"   AWS deployment status: {aws_result['status']}")
    print(f"   Instructions: {aws_result.get('instructions', [])}")
    
    return deployment_manager

def advanced_api_features_example(api_generator):
    """Advanced API features example"""
    print("\n=== Advanced API Features Example ===")
    
    # Add custom endpoint
    print("1. Adding custom endpoint...")
    
    def custom_stats_endpoint():
        """Custom endpoint for model statistics"""
        return {
            "model_stats": {
                "total_predictions": 1250,
                "avg_confidence": 0.87,
                "class_distribution": {"class_0": 650, "class_1": 600},
                "last_updated": "2024-01-15T10:30:00Z"
            }
        }
    
    api_generator.add_custom_endpoint(
        path="/stats",
        methods=["GET"],
        handler_func=custom_stats_endpoint
    )
    
    print("   Custom endpoint /stats added")
    
    # Add monitoring middleware
    print("\n2. Adding monitoring middleware...")
    api_generator.add_monitoring_middleware()
    print("   Monitoring middleware added")
    
    # Add rate limiting
    print("\n3. Adding rate limiting...")
    api_generator.enable_rate_limiting(requests_per_minute=30)
    print("   Rate limiting enabled (30 requests/minute)")
    
    # Add authentication
    print("\n4. Adding authentication...")
    api_generator.add_authentication(api_key="secure-api-key-123")
    print("   Authentication enabled")
    
    # Regenerate API with advanced features
    print("\n5. Regenerating API with advanced features...")
    app = api_generator.generate_api(
        title="Advanced Classification API",
        description="API with advanced features and security",
        version="1.1.0"
    )
    
    print("   Advanced API generated successfully")
    
    # Test custom endpoint
    test_client = api_generator.create_test_client()
    
    # Test without API key (should fail)
    response = test_client.get("/stats")
    print(f"   Custom endpoint without auth: {response.status_code}")
    
    # Test with API key
    response = test_client.get("/stats", headers={"x-api-key": "secure-api-key-123"})
    print(f"   Custom endpoint with auth: {response.status_code}")
    if response.status_code == 200:
        print(f"   Stats response: {response.json()}")

def main():
    """Main API example"""
    print("=== AI/ML Framework - API Generation Example ===")
    
    try:
        # API generation example
        api_generator, app = api_generation_example()
        
        # Local testing example
        local_testing_example(api_generator)
        
        # Deployment example
        deployment_manager = deployment_example(api_generator)
        
        # Advanced features example
        advanced_api_features_example(api_generator)
        
        print("\n=== Summary ===")
        print("Successfully demonstrated:")
        print("  - Automatic API generation from trained models")
        print("  - Local API testing with test client")
        print("  - Docker, Kubernetes, and cloud deployment")
        print("  - Advanced features (auth, rate limiting, monitoring)")
        print("  - Custom endpoint addition")
        print("\nAPI generation example completed!")
        print("\nTo run the API locally:")
        print("  python main.py")
        print("  # Then visit http://localhost:8000/docs")
        
    except Exception as e:
        print(f"Error in API example: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

"""
Example: Deep Learning Network Design

This script demonstrates how to use the AI/ML Framework's deep learning module
for neural network architecture design and training.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import framework modules
from ai_ml_framework.deep_learning import NeuralNetworkDesigner, DeepLearningTrainer, NetworkVisualizer

def create_classification_data():
    """Create sample classification dataset for deep learning"""
    X, y = make_classification(n_samples=3000, n_features=50, n_informative=35, 
                              n_redundant=15, random_state=42)
    
    return X, y

def create_regression_data():
    """Create sample regression dataset for deep learning"""
    X, y = make_regression(n_samples=3000, n_features=40, n_informative=30, 
                           noise=0.1, random_state=42)
    
    return X, y

def network_designer_example():
    """Neural network designer example"""
    print("\n=== Neural Network Designer Example ===")
    
    # Initialize designer
    designer = NeuralNetworkDesigner()
    
    # Get AI recommendations for classification
    print("1. Getting AI recommendations for classification network...")
    classification_recommendations = designer.get_ai_recommendations(
        input_shape=(50,), problem_type='classification', num_classes=2
    )
    
    print("   Recommended architecture:")
    for layer in classification_recommendations['layers']:
        print(f"   - {layer['type']}: {layer.get('units', layer.get('filters', 'N/A'))} units")
    
    # Create classification network
    print("\n2. Creating classification network...")
    classification_model = designer.create_network(
        input_shape=(50,), 
        layers=classification_recommendations['layers'],
        problem_type='classification',
        num_classes=2
    )
    
    print(f"   Model created with {len(classification_model.layers)} layers")
    
    # Get AI recommendations for regression
    print("\n3. Getting AI recommendations for regression network...")
    regression_recommendations = designer.get_ai_recommendations(
        input_shape=(40,), problem_type='regression'
    )
    
    print("   Recommended architecture:")
    for layer in regression_recommendations['layers']:
        print(f"   - {layer['type']}: {layer.get('units', layer.get('filters', 'N/A'))} units")
    
    # Create regression network
    print("\n4. Creating regression network...")
    regression_model = designer.create_network(
        input_shape=(40,), 
        layers=regression_recommendations['layers'],
        problem_type='regression'
    )
    
    print(f"   Model created with {len(regression_model.layers)} layers")
    
    # Export model architectures
    print("\n5. Exporting model architectures...")
    
    # Export to Keras code
    keras_code = designer.export_to_keras(classification_recommendations['layers'])
    with open('classification_model.py', 'w') as f:
        f.write(keras_code)
    print("   Classification model exported to classification_model.py")
    
    keras_code = designer.export_to_keras(regression_recommendations['layers'])
    with open('regression_model.py', 'w') as f:
        f.write(keras_code)
    print("   Regression model exported to regression_model.py")
    
    return classification_model, regression_model

def training_example(classification_model, regression_model):
    """Deep learning training example"""
    print("\n=== Deep Learning Training Example ===")
    
    # Prepare classification data
    X_cls, y_cls = create_classification_data()
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42
    )
    
    # Scale data
    scaler = StandardScaler()
    X_train_cls = scaler.fit_transform(X_train_cls)
    X_test_cls = scaler.transform(X_test_cls)
    
    # Initialize trainer for classification
    print("1. Training classification model...")
    cls_trainer = DeepLearningTrainer(
        model=classification_model,
        problem_type='classification',
        framework='tensorflow'
    )
    
    # Compile model
    cls_trainer.compile_model(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train model
    cls_history = cls_trainer.train(
        X_train_cls, y_train_cls,
        validation_data=(X_test_cls, y_test_cls),
        epochs=20,
        batch_size=32,
        verbose=1
    )
    
    print(f"   Final accuracy: {cls_history['accuracy'][-1]:.3f}")
    print(f"   Final validation accuracy: {cls_history['val_accuracy'][-1]:.3f}")
    
    # Prepare regression data
    X_reg, y_reg = create_regression_data()
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Scale data
    X_train_reg = scaler.fit_transform(X_train_reg)
    X_test_reg = scaler.transform(X_test_reg)
    
    # Initialize trainer for regression
    print("\n2. Training regression model...")
    reg_trainer = DeepLearningTrainer(
        model=regression_model,
        problem_type='regression',
        framework='tensorflow'
    )
    
    # Compile model
    reg_trainer.compile_model(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    # Train model
    reg_history = reg_trainer.train(
        X_train_reg, y_train_reg,
        validation_data=(X_test_reg, y_test_reg),
        epochs=20,
        batch_size=32,
        verbose=1
    )
    
    print(f"   Final loss: {reg_history['loss'][-1]:.3f}")
    print(f"   Final validation loss: {reg_history['val_loss'][-1]:.3f}")
    
    return cls_history, reg_history

def visualization_example(classification_model, regression_model, cls_history, reg_history):
    """Network visualization example"""
    print("\n=== Network Visualization Example ===")
    
    # Initialize visualizer
    visualizer = NetworkVisualizer()
    
    # Plot model architectures
    print("1. Plotting model architectures...")
    
    # Classification model architecture
    visualizer.plot_model_architecture(
        classification_model, 
        title="Classification Model Architecture",
        save_path="classification_architecture.png"
    )
    print("   Classification architecture saved to classification_architecture.png")
    
    # Regression model architecture
    visualizer.plot_model_architecture(
        regression_model, 
        title="Regression Model Architecture",
        save_path="regression_architecture.png"
    )
    print("   Regression architecture saved to regression_architecture.png")
    
    # Plot training history
    print("\n2. Plotting training history...")
    
    # Classification training curves
    visualizer.plot_training_history(
        cls_history,
        title="Classification Training History",
        save_path="classification_history.png"
    )
    print("   Classification history saved to classification_history.png")
    
    # Regression training curves
    visualizer.plot_training_history(
        reg_history,
        title="Regression Training History",
        save_path="regression_history.png"
    )
    print("   Regression history saved to regression_history.png")
    
    # Create interactive dashboard
    print("\n3. Creating interactive dashboard...")
    visualizer.create_training_dashboard(
        cls_history, reg_history,
        save_path="training_dashboard.html"
    )
    print("   Interactive dashboard saved to training_dashboard.html")

def advanced_design_example():
    """Advanced network design example"""
    print("\n=== Advanced Network Design Example ===")
    
    designer = NeuralNetworkDesigner()
    
    # Design CNN for image-like data
    print("1. Designing CNN architecture...")
    cnn_layers = [
        {'type': 'Conv2D', 'filters': 32, 'kernel_size': (3, 3), 'activation': 'relu'},
        {'type': 'MaxPooling2D', 'pool_size': (2, 2)},
        {'type': 'Conv2D', 'filters': 64, 'kernel_size': (3, 3), 'activation': 'relu'},
        {'type': 'MaxPooling2D', 'pool_size': (2, 2)},
        {'type': 'Flatten'},
        {'type': 'Dense', 'units': 128, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.5},
        {'type': 'Dense', 'units': 10, 'activation': 'softmax'}
    ]
    
    cnn_model = designer.create_network(
        input_shape=(28, 28, 1),
        layers=cnn_layers,
        problem_type='classification',
        num_classes=10
    )
    
    print(f"   CNN created with {len(cnn_model.layers)} layers")
    
    # Design LSTM for sequence data
    print("\n2. Designing LSTM architecture...")
    lstm_layers = [
        {'type': 'LSTM', 'units': 64, 'return_sequences': True},
        {'type': 'Dropout', 'rate': 0.2},
        {'type': 'LSTM', 'units': 32},
        {'type': 'Dense', 'units': 1, 'activation': 'sigmoid'}
    ]
    
    lstm_model = designer.create_network(
        input_shape=(50, 10),  # 50 time steps, 10 features
        layers=lstm_layers,
        problem_type='classification'
    )
    
    print(f"   LSTM created with {len(lstm_model.layers)} layers")
    
    # Analyze model complexity
    print("\n3. Analyzing model complexity...")
    
    cnn_complexity = designer.analyze_complexity(cnn_model)
    print(f"   CNN - Parameters: {cnn_complexity['total_parameters']:,}")
    print(f"   CNN - Memory usage: {cnn_complexity['memory_usage_mb']:.2f} MB")
    
    lstm_complexity = designer.analyze_complexity(lstm_model)
    print(f"   LSTM - Parameters: {lstm_complexity['total_parameters']:,}")
    print(f"   LSTM - Memory usage: {lstm_complexity['memory_usage_mb']:.2f} MB")
    
    return cnn_model, lstm_model

def main():
    """Main deep learning example"""
    print("=== AI/ML Framework - Deep Learning Example ===")
    
    try:
        # Network designer example
        classification_model, regression_model = network_designer_example()
        
        # Training example
        cls_history, reg_history = training_example(classification_model, regression_model)
        
        # Visualization example
        visualization_example(classification_model, regression_model, cls_history, reg_history)
        
        # Advanced design example
        cnn_model, lstm_model = advanced_design_example()
        
        print("\n=== Summary ===")
        print("Successfully demonstrated:")
        print("  - AI-powered network design")
        print("  - Model training with TensorFlow")
        print("  - Network visualization")
        print("  - Advanced architecture design (CNN, LSTM)")
        print("\nDeep learning example completed successfully!")
        
    except ImportError as e:
        print(f"TensorFlow/PyTorch not available: {e}")
        print("Please install with: pip install tensorflow or pip install torch")
    except Exception as e:
        print(f"Error in deep learning example: {e}")

if __name__ == "__main__":
    main()

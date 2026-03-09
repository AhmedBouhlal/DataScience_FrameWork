# AI/ML Framework - Examples

This directory contains comprehensive examples demonstrating the capabilities of the AI/ML Framework.

## Example Files

### 1. `preprocessing_example.py`
Demonstrates data preprocessing capabilities:
- Automated data analysis
- Data quality assessment
- Preprocessing recommendations
- Automated preprocessing pipeline

**Usage:**
```bash
python preprocessing_example.py
```

### 2. `automl_example.py`
Shows AutoML functionality:
- Automatic model selection
- Model evaluation and comparison
- Hyperparameter optimization
- Best model identification

**Usage:**
```bash
python automl_example.py
```

### 3. `deep_learning_example.py`
Deep learning capabilities:
- AI-powered network architecture design
- Model training with TensorFlow/PyTorch
- Network visualization
- Training history analysis

**Usage:**
```bash
python deep_learning_example.py
```

### 4. `pipeline_example.py`
Pipeline creation and management:
- Automated scikit-learn pipeline creation
- Custom pipeline configuration
- Pipeline comparison
- Experiment tracking with pipelines

**Usage:**
```bash
python pipeline_example.py
```

### 5. `api_example.py`
REST API generation and deployment:
- Automatic API creation from models
- Local API testing
- Docker deployment
- Kubernetes and cloud deployment

**Usage:**
```bash
python api_example.py
```

### 6. `complete_workflow_example.py`
End-to-end ML workflow:
- Complete pipeline from data to deployment
- Integration of all framework modules
- Comprehensive reporting
- Production-ready output

**Usage:**
```bash
python complete_workflow_example.py
```

## Running Examples

### Prerequisites
Ensure you have the AI/ML Framework installed:
```bash
pip install -e .
```

### Basic Usage
Each example can be run independently:
```bash
cd examples
python preprocessing_example.py
```

### Complete Workflow
For the full experience, run the complete workflow example:
```bash
python complete_workflow_example.py
```

This will demonstrate:
1. Data loading and analysis
2. AI-powered recommendations
3. Automated preprocessing
4. Model training and selection
5. Pipeline creation
6. Experiment tracking
7. API generation
8. Visualization and reporting

## Expected Outputs

### Generated Files
Running the examples will generate various files:
- Model files (.pkl)
- Metadata files (.json)
- API files (main.py, requirements.txt, Dockerfile)
- Visualization files (.png, .html)
- Summary reports (.json)

### API Endpoints
After running API examples, you'll have:
- `/` - Root endpoint
- `/health` - Health check
- `/info` - Model information
- `/predict` - Single prediction
- `/predict/batch` - Batch prediction
- `/docs` - Interactive API documentation

## Customization

### Using Your Own Data
Replace the sample data generation in examples with your own dataset:
```python
# Instead of:
X, y = make_classification(...)

# Use:
df = pd.read_csv('your_data.csv')
```

### Modifying Configurations
Each example allows customization:
- Model parameters
- Preprocessing steps
- API configuration
- Deployment settings

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure the framework is properly installed
2. **Missing Dependencies**: Install required packages with pip
3. **Memory Issues**: Reduce dataset size for complex examples
4. **GPU Issues**: Deep learning examples work on CPU, GPU is optional

### Getting Help

- Check the main framework documentation
- Review example code comments
- Ensure all dependencies are installed

## Next Steps

After running examples:
1. Try with your own datasets
2. Customize model configurations
3. Deploy APIs to production
4. Integrate with your existing workflows
5. Explore advanced features

## Framework Capabilities Demonstrated

The examples showcase all major framework capabilities:

- **Data Processing**: Automated analysis and preprocessing
- **AutoML**: Intelligent model selection and optimization
- **Deep Learning**: Neural network design and training
- **Pipelines**: Scikit-learn pipeline management
- **API Generation**: Automatic REST API creation
- **Experiment Tracking**: ML experiment management
- **Visualization**: Comprehensive plotting and dashboards
- **AI Recommendations**: Intelligent workflow suggestions

Each example is self-contained and can be used as a starting point for your own ML projects.

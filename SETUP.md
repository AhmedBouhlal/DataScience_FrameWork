# Setup Guide

This guide will help you set up the AI/ML Framework on your system.

## System Requirements

### Minimum Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB (16GB+ recommended for deep learning)
- **Storage**: 10GB free space
- **OS**: Windows 10+, macOS 10.14+, Linux (Ubuntu 18.04+)

### Recommended Requirements
- **Python**: 3.9 or 3.10
- **RAM**: 16GB+ (32GB+ for large datasets)
- **GPU**: NVIDIA GPU with CUDA support (optional)
- **Storage**: 50GB+ free space

## Installation Steps

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/ai-ml-framework.git
cd ai-ml-framework
```

### Step 2: Create Virtual Environment
```bash
# Using venv
python -m venv ai_ml_env

# Activate on Windows
ai_ml_env\Scripts\activate

# Activate on macOS/Linux
source ai_ml_env/bin/activate
```

### Step 3: Install Dependencies
```bash
# Install basic requirements
pip install -r requirements.txt

# For development
pip install -e ".[dev]"

# For GPU support (optional)
pip install tensorflow-gpu torch torchvision
```

### Step 4: Verify Installation
```bash
# Test basic functionality
python -c "from ai_ml_framework.preprocessing import DataAnalyzer; print('Installation successful!')"

# Run example
python examples/preprocessing_example.py
```

## Optional Setups

### GPU Support (NVIDIA)
```bash
# Check CUDA version
nvidia-smi

# Install CUDA toolkit (if not installed)
# Visit: https://developer.nvidia.com/cuda-downloads

# Install cuDNN
# Visit: https://developer.nvidia.com/cudnn

# Install GPU versions
pip install tensorflow-gpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### MLflow Setup
```bash
# Install MLflow
pip install mlflow

# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Set tracking URI
export MLFLOW_TRACKING_URI=http://localhost:5000
```

### Weights & Biases Setup
```bash
# Install W&B
pip install wandb

# Login
wandb login

# Set API key
export WANDB_API_KEY=your_api_key_here
```

### Docker Setup
```bash
# Install Docker
# Visit: https://docs.docker.com/get-docker/

# Build Docker image
docker build -t ai-ml-framework .

# Run container
docker run -p 8000:8000 ai-ml-framework
```

## IDE Setup

### VS Code
1. Install Python extension
2. Install Pylance for IntelliSense
3. Install Jupyter extension
4. Configure settings:

```json
{
    "python.defaultInterpreterPath": "./ai_ml_env/bin/python",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": true,
    "python.formatting.provider": "black"
}
```

### PyCharm
1. Open project
2. Configure Python interpreter to use virtual environment
3. Enable code inspection
4. Configure run configurations

### Jupyter Notebook
```bash
# Install Jupyter
pip install jupyterlab

# Start Jupyter
jupyter lab

# Install kernel
python -m ipykernel install --user --name=ai_ml_env
```

## Environment Configuration

### Environment Variables
Create `.env` file:
```env
# Framework settings
FRAMEWORK_LOG_LEVEL=INFO
FRAMEWORK_DATA_DIR=./data
FRAMEWORK_MODEL_DIR=./models

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=default

# Weights & Biases
WANDB_PROJECT=ai-ml-framework
WANDB_ENTITY=your_username

# GPU settings
CUDA_VISIBLE_DEVICES=0
TF_FORCE_GPU_ALLOW_GROWTH=true

# API settings
API_HOST=localhost
API_PORT=8000
API_DEBUG=false
```

### Configuration Files
Create `config.yaml`:
```yaml
framework:
  log_level: INFO
  data_dir: ./data
  model_dir: ./models
  experiment_dir: ./experiments

preprocessing:
  default_imputation: median
  default_scaling: standard
  handle_unknown: ignore

automl:
  max_trials: 100
  timeout: 3600
  cv_folds: 5

deep_learning:
  default_framework: tensorflow
  batch_size: 32
  epochs: 100
  early_stopping: true

api:
  host: localhost
  port: 8000
  workers: 1
  reload: false
```

## Database Setup

### SQLite (Default)
No setup required - uses local SQLite database.

### PostgreSQL (Optional)
```bash
# Install PostgreSQL
# Ubuntu/Debian: sudo apt-get install postgresql postgresql-contrib
# macOS: brew install postgresql
# Windows: Download from postgresql.org

# Create database
createdb ai_ml_framework

# Set connection string
export DATABASE_URL=postgresql://username:password@localhost/ai_ml_framework
```

### Redis (Optional)
```bash
# Install Redis
# Ubuntu/Debian: sudo apt-get install redis-server
# macOS: brew install redis
# Windows: Download from redis.io

# Start Redis
redis-server

# Set Redis URL
export REDIS_URL=redis://localhost:6379/0
```

## Testing Setup

### Run Tests
```bash
# Install test dependencies
pip install pytest pytest-cov pytest-mock

# Run all tests
pytest

# Run with coverage
pytest --cov=ai_ml_framework --cov-report=html

# Run specific tests
pytest tests/test_preprocessing.py -v
```

### Test Configuration
Create `pytest.ini`:
```ini
[tool:pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short
markers =
    slow: marks tests as slow
    integration: marks tests as integration tests
```

## Development Setup

### Pre-commit Hooks
```bash
# Install pre-commit
pip install pre-commit

# Install hooks
pre-commit install

# Run hooks manually
pre-commit run --all-files
```

### Code Formatting
```bash
# Install formatters
pip install black isort flake8 mypy

# Format code
black .
isort .

# Lint code
flake8 ai_ml_framework/

# Type checking
mypy ai_ml_framework/
```

## Troubleshooting

### Common Issues

#### Import Errors
```bash
# Ensure framework is installed in development mode
pip install -e .

# Check Python path
python -c "import sys; print(sys.path)"
```

#### GPU Issues
```bash
# Check CUDA installation
nvidia-smi

# Check TensorFlow GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Check PyTorch GPU
python -c "import torch; print(torch.cuda.is_available())"
```

#### Memory Issues
```bash
# Reduce batch size
export FRAMEWORK_BATCH_SIZE=16

# Use CPU instead of GPU
export CUDA_VISIBLE_DEVICES=""

# Use data streaming
export FRAMEWORK_STREAMING=true
```

#### Permission Issues
```bash
# Fix permissions on Unix systems
chmod +x scripts/*.sh

# Use virtual environment
# Avoid sudo pip install
```

### Performance Optimization

#### Memory Optimization
```python
# Use memory-efficient settings
import os
os.environ['FRAMEWORK_MEMORY_LIMIT'] = '8GB'
os.environ['FRAMEWORK_USE_MEMORY_MAPPING'] = 'true'
```

#### GPU Optimization
```python
# Enable GPU memory growth
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

#### Parallel Processing
```python
# Enable parallel processing
import os
os.environ['FRAMEWORK_N_JOBS'] = '-1'  # Use all cores
os.environ['FRAMEWORK_BACKEND'] = 'threading'
```

## Verification

### Basic Verification
```bash
# Run basic test
python -c "
from ai_ml_framework.preprocessing import DataAnalyzer
from ai_ml_framework.auto_ml import AutoMLSelector
print('✅ Framework installed successfully!')
"
```

### Full Verification
```bash
# Run complete workflow example
python examples/complete_workflow_example.py

# Run API example
python examples/api_example.py

# Test API
curl http://localhost:8000/health
```

## Next Steps

1. **Explore Examples**: Check the `examples/` directory
2. **Read Documentation**: Visit the documentation site
3. **Join Community**: Join our Discord server
4. **Contribute**: Check the contributing guide

## Support

If you encounter issues:

1. Check the [Troubleshooting](#troubleshooting) section
2. Search [GitHub Issues](https://github.com/your-username/ai-ml-framework/issues)
3. Join our [Discord](https://discord.gg/ai-ml-framework)
4. Email support@ai-ml-framework.com

## Updates

### Check for Updates
```bash
# Update framework
git pull origin main
pip install -e .

# Update dependencies
pip install --upgrade -r requirements.txt
```

### Version Management
```bash
# Check version
python -c "import ai_ml_framework; print(ai_ml_framework.__version__)"

# Switch versions
git checkout v1.0.0
pip install -e .
```

---

**Happy Machine Learning! 🚀**

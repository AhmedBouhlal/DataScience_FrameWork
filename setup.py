from setuptools import setup, find_packages

# Read README
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

# Core requirements (minimal installation)
core_requirements = [
    "numpy>=1.21.0",
    "pandas>=1.3.0",
    "scikit-learn>=1.0.0",
    "scipy>=1.7.0",
    "matplotlib>=3.5.0",
    "seaborn>=0.11.0",
    "plotly>=5.6.0",
    "fastapi>=0.68.0",
    "uvicorn[standard]>=0.15.0",
    "pydantic>=1.8.0",
    "joblib>=1.1.0",
    "tqdm>=4.62.0",
    "pyyaml>=6.0",
    "requests>=2.27.0",
]

# Development requirements
dev_requirements = [
    "pytest>=6.2.0",
    "pytest-cov>=3.0.0",
    "black>=22.0.0",
    "flake8>=4.0.0",
    "mypy>=0.931",
    "pre-commit>=2.17.0",
    "isort>=5.10.0",
    "sphinx>=4.4.0",
    "sphinx-rtd-theme>=1.0.0",
    "jupyter>=1.0.0",
    "ipykernel>=6.4.0",
]

# Deep learning requirements
dl_requirements = [
    "tensorflow>=2.8.0",
    "torch>=1.11.0",
    "torchvision>=0.12.0",
    "keras>=2.8.0",
]

# Experiment tracking requirements
tracking_requirements = [
    "mlflow>=1.20.0",
    "wandb>=0.12.0",
    "neptune-client>=0.7.0",
]

# Dashboard requirements
dashboard_requirements = [
    "streamlit>=1.5.0",
    "dash>=2.0.0",
    "bokeh>=2.4.0",
]

# AutoML requirements
automl_requirements = [
    "xgboost>=1.5.0",
    "lightgbm>=3.3.0",
    "catboost>=1.0.0",
    "optuna>=3.0.0",
]

# API requirements
api_requirements = [
    "python-multipart>=0.0.5",
    "httpx>=0.22.0",
    "aiohttp>=3.8.0",
]

# Visualization requirements
viz_requirements = [
    "networkx>=2.6.0",
    "shap>=0.40.0",
    "lime>=0.2.0",
]

# Optional extras
extras_require = {
    "dev": dev_requirements,
    "deep-learning": dl_requirements,
    "tracking": tracking_requirements,
    "dashboard": dashboard_requirements,
    "automl": automl_requirements,
    "api": api_requirements,
    "visualization": viz_requirements,
    "all": [
        *dev_requirements,
        *dl_requirements,
        *tracking_requirements,
        *dashboard_requirements,
        *automl_requirements,
        *api_requirements,
        *viz_requirements,
    ]
}

setup(
    name="ai-ml-framework",
    version="1.0.0",
    author="AI/ML Framework Team",
    author_email="support@ai-ml-framework.com",
    description="A comprehensive, modular, and intelligent AI/ML framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/ai-ml-framework",
    project_urls={
        "Bug Tracker": "https://github.com/your-username/ai-ml-framework/issues",
        "Documentation": "https://docs.ai-ml-framework.com",
        "Source Code": "https://github.com/your-username/ai-ml-framework",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=core_requirements,
    extras_require=extras_require,
    include_package_data=True,
    package_data={
        "ai_ml_framework": [
            "data/*.csv",
            "models/*.pkl",
            "templates/*.html",
            "static/*.css",
            "static/*.js",
        ]
    },
    entry_points={
        "console_scripts": [
            "ai-ml-framework=ai_ml_framework.cli:main",
            "aml-preprocess=ai_ml_framework.preprocessing.cli:main",
            "aml-train=ai_ml_framework.auto_ml.cli:main",
            "aml-deploy=ai_ml_framework.api.cli:main",
            "aml-track=ai_ml_framework.experiments.cli:main",
        ],
    },
    keywords=[
        "machine learning",
        "artificial intelligence",
        "automl",
        "deep learning",
        "data science",
        "mlops",
        "model deployment",
        "experiment tracking",
        "data preprocessing",
        "neural networks",
        "api generation",
        "visualization",
    ],
    zip_safe=False,
)

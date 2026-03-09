"""
AI/ML Framework - API Module

This module provides automatic REST API generation for trained models
with FastAPI, including endpoint generation, validation, and deployment.
"""

from .api_generator import APIGenerator
from .deployment import APIDeployment

__all__ = ['APIGenerator', 'APIDeployment']

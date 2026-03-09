"""
AI/ML Framework - Pipeline Module

This module provides automated pipeline creation with scikit-learn,
including preprocessing, model training, and automatic versioning.
"""

from .pipeline_creator import PipelineCreator
from .pipeline_manager import PipelineManager

__all__ = ['PipelineCreator', 'PipelineManager']

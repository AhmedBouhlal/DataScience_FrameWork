"""
AI/ML Framework - Data Preprocessing Module

This module provides intelligent data analysis and preprocessing capabilities
including automatic feature type detection, missing value handling, and
AI-powered preprocessing recommendations.
"""

from .analyzer import DataAnalyzer
from .preprocessor import AutoPreprocessor
from .recommender import PreprocessingRecommender

__all__ = ['DataAnalyzer', 'AutoPreprocessor', 'PreprocessingRecommender']

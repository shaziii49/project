"""
Smart Resume Mining & Analytics System
Data Mining Project - Source Code Package
"""

__version__ = "1.0.0"
__author__ = "shozab and shazii"
__course__ = "Data Mining & Warehousing"

from .data_loader import load_dataset, inspect_dataset, auto_detect_columns
from .etl_pipeline import ETLPipeline
from .classification import ResumeClassifier
from .clustering import CandidateClusterer
from .association_mining import SkillAssociationMiner
from .outlier_detection import ResumeOutlierDetector

__all__ = [
    'load_dataset',
    'inspect_dataset',
    'auto_detect_columns',
    'ETLPipeline',
    'ResumeClassifier',
    'CandidateClusterer',
    'SkillAssociationMiner',
    'ResumeOutlierDetector'
]
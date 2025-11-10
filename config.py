"""
Configuration File for Research Paper QA System
Centralized configuration for easy customization
"""

import os
from pathlib import Path


class Config:
    """Configuration class for the QA system."""
    
    # Project paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    CACHE_DIR = BASE_DIR / ".cache"
    
    # Model configurations
    EMBEDDING_MODELS = {
        'mpnet': 'sentence-transformers/all-mpnet-base-v2',
        'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
        'scibert': 'pritamdeka/S-PubMedBert-MS-MARCO'
    }
    
    QA_MODELS = {
        'roberta': 'deepset/roberta-base-squad2',
        'scibert': 'allenai/scibert_scivocab_uncased',
        'distilbert': 'distilbert-base-cased-distilled-squad'
    }
    
    # Default model selections
    DEFAULT_EMBEDDING_MODEL = 'mpnet'
    DEFAULT_QA_MODEL = 'roberta'
    
    # Text processing parameters (MAXIMUM COVERAGE & COMPREHENSION)
    DEFAULT_CHUNK_SIZE = 1024  # LARGE chunks to capture full context
    DEFAULT_CHUNK_OVERLAP = 200  # HIGH overlap to not miss anything
    MAX_CHUNK_SIZE = 2048
    MIN_CHUNK_SIZE = 512
    
    # Retrieval parameters (COMPREHENSIVE SEARCH)
    DEFAULT_TOP_K = 20  # Search MANY sections
    MAX_TOP_K = 30
    DEFAULT_SIMILARITY_THRESHOLD = 0.05  # Accept almost everything
    
    # QA parameters (SHOW ALL ANSWERS - LET USER JUDGE)
    DEFAULT_CONFIDENCE_THRESHOLD = 0.05  # Accept 5%+ confidence
    MIN_CONFIDENCE_THRESHOLD = 0.05  # Show everything
    MIN_CONSISTENCY_THRESHOLD = 0.0  # No rejection based on consistency
    MAX_CONFIDENCE_THRESHOLD = 1.0
    MAX_ANSWER_LENGTH = 1000  # Allow very comprehensive answers
    MIN_ANSWER_WORDS = 1  # Accept even single meaningful words
    MIN_ANSWER_LENGTH = 3  # Minimum 3 characters
    
    # FAISS index settings
    FAISS_INDEX_TYPE = 'flatip'  # 'flatip', 'flatl2', or 'ivfflat'
    
    # File upload settings
    SUPPORTED_FILE_TYPES = ['pdf', 'docx', 'txt']
    MAX_FILE_SIZE_MB = 50
    
    # Performance settings
    EMBEDDING_BATCH_SIZE = 32
    USE_GPU = True  # Set to False to force CPU usage
    
    # UI settings
    APP_TITLE = "Research Paper Question Answering System"
    APP_ICON = "📚"
    LAYOUT = "wide"
    
    # Logging
    LOG_LEVEL = "INFO"
    ENABLE_VERBOSE_LOGGING = False
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist."""
        cls.DATA_DIR.mkdir(exist_ok=True)
        cls.MODELS_DIR.mkdir(exist_ok=True)
        cls.CACHE_DIR.mkdir(exist_ok=True)
    
    @classmethod
    def get_device(cls):
        """Get the appropriate device (cuda or cpu)."""
        if cls.USE_GPU:
            import torch
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return 'cpu'
    
    @classmethod
    def get_embedding_model_path(cls, model_name: str = None):
        """Get the full path for an embedding model."""
        model_name = model_name or cls.DEFAULT_EMBEDDING_MODEL
        return cls.EMBEDDING_MODELS.get(model_name)
    
    @classmethod
    def get_qa_model_path(cls, model_name: str = None):
        """Get the full path for a QA model."""
        model_name = model_name or cls.DEFAULT_QA_MODEL
        return cls.QA_MODELS.get(model_name)


# Create directories on import
Config.create_directories()


if __name__ == "__main__":
    # Display current configuration
    print("=" * 60)
    print("Research Paper QA System - Configuration")
    print("=" * 60)
    print(f"\nBase Directory: {Config.BASE_DIR}")
    print(f"Data Directory: {Config.DATA_DIR}")
    print(f"Models Directory: {Config.MODELS_DIR}")
    print(f"\nDefault Embedding Model: {Config.DEFAULT_EMBEDDING_MODEL}")
    print(f"  Path: {Config.get_embedding_model_path()}")
    print(f"\nDefault QA Model: {Config.DEFAULT_QA_MODEL}")
    print(f"  Path: {Config.get_qa_model_path()}")
    print(f"\nChunk Size: {Config.DEFAULT_CHUNK_SIZE}")
    print(f"Top-K Retrieval: {Config.DEFAULT_TOP_K}")
    print(f"Confidence Threshold: {Config.DEFAULT_CONFIDENCE_THRESHOLD}")
    print(f"\nDevice: {Config.get_device()}")
    print(f"Supported File Types: {', '.join(Config.SUPPORTED_FILE_TYPES)}")
    print("=" * 60)


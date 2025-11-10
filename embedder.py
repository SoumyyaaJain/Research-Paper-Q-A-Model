"""
Semantic Embedding Module using Sentence Transformers
Supports SPECTER2 for scientific text and all-mpnet-base-v2 as alternative
"""

import numpy as np
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import torch


class DocumentEmbedder:
    """
    Generate semantic embeddings for research paper chunks using state-of-the-art models.
    """
    
    SUPPORTED_MODELS = {
        'mpnet': 'sentence-transformers/all-mpnet-base-v2',
        'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
        'scibert': 'pritamdeka/S-PubMedBert-MS-MARCO'
    }
    
    def __init__(self, model_name: str = 'mpnet', device: Optional[str] = None):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the model to use ('mpnet', 'minilm', or 'scibert')
            device: Device to run the model on ('cuda', 'cpu', or None for auto-detect)
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Model '{model_name}' not supported. "
                f"Choose from: {list(self.SUPPORTED_MODELS.keys())}"
            )
        
        # Auto-detect device if not specified
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.model_name = model_name
        self.model_path = self.SUPPORTED_MODELS[model_name]
        
        print(f"Loading embedding model: {self.model_path}")
        print(f"Using device: {self.device}")
        
        try:
            self.model = SentenceTransformer(self.model_path, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            raise Exception(f"Error loading embedding model: {str(e)}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text string.
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding vector
        """
        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True  # Normalize for cosine similarity
            )
            return embedding
        except Exception as e:
            raise Exception(f"Error generating embedding: {str(e)}")
    
    def embed_batch(self, texts: List[str], batch_size: int = 32, 
                   show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches for efficiency.
        
        Args:
            texts: List of input texts to embed
            batch_size: Number of texts to process in each batch
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of shape (num_texts, embedding_dim)
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
                normalize_embeddings=True
            )
            return embeddings
        except Exception as e:
            raise Exception(f"Error generating batch embeddings: {str(e)}")
    
    def embed_chunks(self, chunks: List[Dict[str, any]], 
                    batch_size: int = 32) -> List[Dict[str, any]]:
        """
        Generate embeddings for document chunks and attach them to chunk metadata.
        
        Args:
            chunks: List of chunk dictionaries from PaperReader
            batch_size: Batch size for encoding
            
        Returns:
            List of chunk dictionaries with added 'embedding' field
        """
        # Extract text from chunks
        texts = [chunk['text'] for chunk in chunks]
        
        print(f"Generating embeddings for {len(texts)} chunks...")
        
        # Generate embeddings
        embeddings = self.embed_batch(texts, batch_size=batch_size)
        
        # Attach embeddings to chunks
        embedded_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_with_embedding = chunk.copy()
            chunk_with_embedding['embedding'] = embedding
            embedded_chunks.append(chunk_with_embedding)
        
        print(f"Successfully embedded {len(embedded_chunks)} chunks")
        
        return embedded_chunks
    
    def compute_similarity(self, embedding1: np.ndarray, 
                          embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        # Since embeddings are already normalized, dot product = cosine similarity
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the current embedding model.
        
        Returns:
            Dictionary containing model metadata
        """
        return {
            'model_name': self.model_name,
            'model_path': self.model_path,
            'embedding_dimension': self.embedding_dim,
            'device': self.device,
            'max_seq_length': self.model.max_seq_length
        }


class EmbeddingCache:
    """
    Simple in-memory cache for embeddings to avoid recomputation.
    """
    
    def __init__(self):
        self.cache = {}
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """Get cached embedding for text if available."""
        return self.cache.get(text)
    
    def set(self, text: str, embedding: np.ndarray):
        """Store embedding in cache."""
        self.cache[text] = embedding
    
    def clear(self):
        """Clear all cached embeddings."""
        self.cache.clear()
    
    def size(self) -> int:
        """Get number of cached embeddings."""
        return len(self.cache)


if __name__ == "__main__":
    # Example usage
    embedder = DocumentEmbedder(model_name='mpnet')
    
    # Test single embedding
    sample_text = "Deep learning has revolutionized natural language processing."
    embedding = embedder.embed_text(sample_text)
    print(f"Embedding shape: {embedding.shape}")
    
    # Test batch embedding
    sample_texts = [
        "Neural networks are computational models.",
        "Transformers use self-attention mechanisms.",
        "BERT is a pre-trained language model."
    ]
    batch_embeddings = embedder.embed_batch(sample_texts, show_progress=False)
    print(f"Batch embeddings shape: {batch_embeddings.shape}")
    
    # Test similarity
    sim = embedder.compute_similarity(batch_embeddings[0], batch_embeddings[1])
    print(f"Similarity between first two texts: {sim:.4f}")


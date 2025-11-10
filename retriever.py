"""
FAISS-based Retrieval Module for Semantic Search
Efficiently retrieve relevant document chunks using vector similarity
"""

import numpy as np
import faiss
from typing import List, Dict, Optional, Tuple
import pickle
import os


class FAISSRetriever:
    """
    FAISS-based retriever for efficient semantic search over document chunks.
    """
    
    def __init__(self, embedding_dim: int = 768):
        """
        Initialize the FAISS retriever.
        
        Args:
            embedding_dim: Dimension of the embedding vectors
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.chunks = []
        self.is_trained = False
    
    def build_index(self, chunks: List[Dict[str, any]], index_type: str = 'flatl2'):
        """
        Build FAISS index from embedded chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'embedding' field
            index_type: Type of FAISS index ('flatl2', 'flatip', or 'ivfflat')
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunks list")
        
        # Verify all chunks have embeddings
        if 'embedding' not in chunks[0]:
            raise ValueError("Chunks must have 'embedding' field. Run embedder first.")
        
        self.chunks = chunks
        
        # Extract embeddings
        embeddings = np.array([chunk['embedding'] for chunk in chunks]).astype('float32')
        
        print(f"Building FAISS index with {len(chunks)} chunks...")
        print(f"Embedding shape: {embeddings.shape}")
        
        # Build appropriate index type
        if index_type == 'flatl2':
            # L2 (Euclidean) distance - good for general use
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        elif index_type == 'flatip':
            # Inner product - good for normalized embeddings (cosine similarity)
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        elif index_type == 'ivfflat':
            # IVFFlat - faster for large datasets
            nlist = min(100, len(chunks) // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
            self.index.train(embeddings)
            self.is_trained = True
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Add embeddings to index
        self.index.add(embeddings)
        
        print(f"Index built successfully. Total vectors: {self.index.ntotal}")
    
    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, any]]:
        """
        Retrieve top-k most similar chunks to the query.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to retrieve
            
        Returns:
            List of dictionaries containing retrieved chunks and similarity scores
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        if len(self.chunks) == 0:
            raise ValueError("No chunks available for retrieval.")
        
        # Ensure query is 2D array
        query_embedding = np.array([query_embedding]).astype('float32')
        
        # Limit top_k to available chunks
        top_k = min(top_k, len(self.chunks))
        
        # Search the index
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for idx, (distance, chunk_idx) in enumerate(zip(distances[0], indices[0])):
            if chunk_idx < len(self.chunks):  # Valid index
                chunk = self.chunks[chunk_idx].copy()
                
                # Convert distance to similarity score
                # For IndexFlatIP (inner product), distance is already similarity
                # For IndexFlatL2, convert L2 distance to similarity
                if isinstance(self.index, faiss.IndexFlatIP) or isinstance(self.index, faiss.IndexIVFFlat):
                    similarity = float(distance)
                else:  # L2 distance
                    # Convert L2 distance to similarity (0 to 1 range)
                    similarity = 1.0 / (1.0 + float(distance))
                
                chunk['similarity_score'] = similarity
                chunk['rank'] = idx + 1
                chunk['distance'] = float(distance)
                
                # Remove embedding from result to save memory
                if 'embedding' in chunk:
                    del chunk['embedding']
                
                results.append(chunk)
        
        return results
    
    def retrieve_with_threshold(self, query_embedding: np.ndarray, 
                               top_k: int = 5, 
                               similarity_threshold: float = 0.3) -> List[Dict[str, any]]:
        """
        Retrieve chunks that meet a minimum similarity threshold.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to retrieve
            similarity_threshold: Minimum similarity score (0 to 1)
            
        Returns:
            List of chunks with similarity >= threshold
        """
        results = self.retrieve(query_embedding, top_k)
        
        # Filter by threshold
        filtered_results = [
            chunk for chunk in results 
            if chunk['similarity_score'] >= similarity_threshold
        ]
        
        return filtered_results
    
    def get_context(self, query_embedding: np.ndarray, 
                   top_k: int = 3, 
                   similarity_threshold: float = 0.3,
                   max_tokens: int = 1024) -> Tuple[str, List[Dict[str, any]]]:
        """
        Retrieve and combine context from top-k chunks for QA.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of chunks to retrieve
            similarity_threshold: Minimum similarity threshold
            max_tokens: Maximum approximate tokens in combined context
            
        Returns:
            Tuple of (combined_context_text, list_of_source_chunks)
        """
        # Retrieve relevant chunks
        chunks = self.retrieve_with_threshold(
            query_embedding, 
            top_k=top_k, 
            similarity_threshold=similarity_threshold
        )
        
        if not chunks:
            return "", []
        
        # Combine chunks with separator
        context_parts = []
        total_chars = 0
        max_chars = max_tokens * 4  # Rough approximation (1 token ≈ 4 chars)
        
        for chunk in chunks:
            text = chunk['text']
            if total_chars + len(text) > max_chars:
                # Truncate if exceeds limit
                remaining = max_chars - total_chars
                if remaining > 100:  # Only add if meaningful
                    context_parts.append(text[:remaining] + "...")
                break
            context_parts.append(text)
            total_chars += len(text)
        
        combined_context = "\n\n".join(context_parts)
        
        return combined_context, chunks
    
    def save_index(self, index_path: str, chunks_path: str):
        """
        Save FAISS index and chunks to disk.
        
        Args:
            index_path: Path to save the FAISS index
            chunks_path: Path to save the chunks (pickle)
        """
        if self.index is None:
            raise ValueError("No index to save. Build index first.")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save chunks (without embeddings to save space)
        chunks_to_save = []
        for chunk in self.chunks:
            chunk_copy = chunk.copy()
            if 'embedding' in chunk_copy:
                del chunk_copy['embedding']
            chunks_to_save.append(chunk_copy)
        
        with open(chunks_path, 'wb') as f:
            pickle.dump(chunks_to_save, f)
        
        print(f"Index saved to {index_path}")
        print(f"Chunks saved to {chunks_path}")
    
    def load_index(self, index_path: str, chunks_path: str):
        """
        Load FAISS index and chunks from disk.
        
        Args:
            index_path: Path to the FAISS index file
            chunks_path: Path to the chunks file (pickle)
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(chunks_path):
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load chunks
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        print(f"Index loaded from {index_path}")
        print(f"Chunks loaded from {chunks_path}")
        print(f"Total vectors: {self.index.ntotal}")
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get statistics about the current index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            'total_chunks': len(self.chunks),
            'embedding_dim': self.embedding_dim,
            'index_size': self.index.ntotal if self.index else 0,
            'is_trained': self.is_trained,
            'index_type': type(self.index).__name__ if self.index else None
        }


if __name__ == "__main__":
    # Example usage
    print("FAISS Retriever - Example Usage")
    
    # Simulate some chunks with embeddings
    from embedder import DocumentEmbedder
    
    embedder = DocumentEmbedder(model_name='mpnet')  # Using mpnet for faster testing
    
    sample_chunks = [
        {'chunk_id': 0, 'text': 'Deep learning uses neural networks with multiple layers.'},
        {'chunk_id': 1, 'text': 'Natural language processing deals with human language.'},
        {'chunk_id': 2, 'text': 'Transformers revolutionized NLP with attention mechanisms.'},
    ]
    
    # Embed chunks
    embedded_chunks = embedder.embed_chunks(sample_chunks)
    
    # Build index
    retriever = FAISSRetriever(embedding_dim=embedder.embedding_dim)
    retriever.build_index(embedded_chunks, index_type='flatip')
    
    # Test retrieval
    query = "What are transformers in NLP?"
    query_embedding = embedder.embed_text(query)
    results = retriever.retrieve(query_embedding, top_k=2)
    
    print("\nQuery:", query)
    print("\nTop Results:")
    for result in results:
        print(f"  Rank {result['rank']}: {result['text'][:60]}... (Score: {result['similarity_score']:.4f})")



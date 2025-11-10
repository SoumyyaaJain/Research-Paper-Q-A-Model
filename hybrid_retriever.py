"""
Hybrid Retriever - Combines Semantic Search + Keyword Matching
IMPROVED: Now with question-type awareness and diversity boosting!
"""

import numpy as np
from typing import List, Dict, Tuple
import re
from collections import Counter


class HybridRetriever:
    """
    Combines semantic similarity with keyword matching for better retrieval.
    """
    
    def __init__(self, faiss_retriever, embedder):
        """
        Initialize hybrid retriever.
        
        Args:
            faiss_retriever: The FAISS-based semantic retriever
            embedder: Document embedder for semantic search
        """
        self.faiss_retriever = faiss_retriever
        self.embedder = embedder
    
    def retrieve_hybrid(self, question: str, question_embedding: np.ndarray, 
                       top_k: int = 20, alpha: float = 0.7) -> List[Dict]:
        """
        Hybrid retrieval combining semantic similarity and keyword matching.
        
        Args:
            question: The question text
            question_embedding: Question embedding vector
            top_k: Number of results to return
            alpha: Weight for semantic score (1-alpha for keyword score)
            
        Returns:
            List of chunks ranked by hybrid score
        """
        # 1. Get semantic results
        semantic_results = self.faiss_retriever.retrieve(question_embedding, top_k=top_k * 2)
        
        # 2. Extract keywords from question
        keywords = self._extract_keywords(question)
        
        # 3. Calculate keyword match scores
        for chunk in semantic_results:
            keyword_score = self._calculate_keyword_score(chunk['text'], keywords)
            chunk['keyword_score'] = keyword_score
            
            # Combine scores
            chunk['hybrid_score'] = (
                alpha * chunk['similarity_score'] + 
                (1 - alpha) * keyword_score
            )
        
        # 4. Re-rank by hybrid score
        semantic_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        # Return top-k
        return semantic_results[:top_k]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extract important keywords from text.
        
        Args:
            text: Input text
            
        Returns:
            List of keywords
        """
        # Remove common words
        stop_words = {
            'what', 'is', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 
            'of', 'and', 'or', 'but', 'this', 'that', 'with', 'from', 'are',
            'was', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does',
            'did', 'will', 'would', 'could', 'should', 'can', 'may', 'might',
            'it', 'its', 'they', 'them', 'their', 'how', 'why', 'when', 'where',
            'which', 'who', 'whom', 'whose', 'these', 'those', 'as', 'by'
        }
        
        # Tokenize and clean
        words = re.findall(r'\b[a-z]+\b', text.lower())
        
        # Filter stop words and short words
        keywords = [w for w in words if w not in stop_words and len(w) > 3]
        
        # Get unique keywords
        return list(set(keywords))
    
    def _calculate_keyword_score(self, text: str, keywords: List[str]) -> float:
        """
        Calculate keyword matching score.
        
        Args:
            text: Text to score
            keywords: List of keywords to match
            
        Returns:
            Keyword match score (0-1)
        """
        if not keywords:
            return 0.0
        
        text_lower = text.lower()
        
        # Count keyword matches
        matches = sum(1 for kw in keywords if kw in text_lower)
        
        # Normalize by number of keywords
        score = matches / len(keywords)
        
        # Boost if multiple keywords found together
        if matches > 1:
            score = min(1.0, score * 1.2)
        
        return float(score)
    
    def _detect_question_type(self, question: str) -> Tuple[str, List[str]]:
        """
        Detect question type and boost relevant sections.
        CRITICAL FIX: Helps find RESULTS instead of REFERENCES!
        
        Args:
            question: The question text
            
        Returns:
            Tuple of (question_type, boost_keywords)
        """
        question_lower = question.lower()
        
        # Results/Outcome questions - BOOST results sections!
        if any(word in question_lower for word in ['result', 'outcome', 'finding', 'achieve', 'performance', 'accuracy', 'score', 'metric']):
            return ('results', ['result', 'results', 'finding', 'findings', 'outcome', 'outcomes', 'performance', 'accuracy', 'achieved', 'evaluation', 'metric', 'precision', 'recall', 'f1', 'score', 'improvement'])
        
        # Methodology questions
        elif any(word in question_lower for word in ['method', 'approach', 'technique', 'algorithm', 'process', 'how did']):
            return ('methodology', ['method', 'methodology', 'approach', 'technique', 'algorithm', 'process', 'implementation', 'architecture', 'model', 'framework', 'proposed'])
        
        # Objective/Goal questions
        elif any(word in question_lower for word in ['objective', 'goal', 'aim', 'purpose', 'contribution', 'main']):
            return ('objective', ['objective', 'goal', 'aim', 'purpose', 'contribution', 'propose', 'present', 'introduce'])
        
        # Dataset questions
        elif any(word in question_lower for word in ['dataset', 'data', 'corpus']):
            return ('dataset', ['dataset', 'data', 'corpus', 'collection', 'samples', 'training', 'test'])
        
        # General
        else:
            return ('general', [])
    
    def get_best_chunks_for_question(self, question: str, 
                                     question_embedding: np.ndarray,
                                     top_k: int = 10) -> List[Dict]:
        """
        Get the best chunks for answering a question using hybrid approach.
        CRITICAL FIX: More chunks + stricter diversity + question-specific boosting!
        
        Args:
            question: The question
            question_embedding: Question embedding
            top_k: Number of chunks to return
            
        Returns:
            Best matching chunks with MAXIMUM diversity
        """
        # Extract keywords from question itself (IMPORTANT!)
        question_keywords = self._extract_keywords(question)
        
        # Detect question type to boost relevant sections
        q_type, boost_keywords = self._detect_question_type(question)
        
        # Use hybrid retrieval - GET WAY MORE CANDIDATES!
        chunks = self.retrieve_hybrid(
            question, 
            question_embedding, 
            top_k=top_k * 4,  # Get 4x more candidates (40 for top_k=10!)
            alpha=0.55  # 55% semantic, 45% keyword (more keyword focus)
        )
        
        # AGGRESSIVE BOOSTING - Make question-specific chunks rank higher!
        for chunk in chunks:
            boost = 0.0
            text_lower = chunk['text'].lower()
            
            # Boost 1: Question-specific keywords (HIGHEST PRIORITY!)
            for kw in question_keywords:
                if kw in text_lower:
                    boost += 0.10  # 10% per question keyword! (was 5%)
            
            # Boost 2: Type keywords (medium priority)
            for keyword in boost_keywords:
                if keyword in text_lower:
                    boost += 0.04  # 4% per type keyword
            
            # Apply boost (max 60% for super-relevant chunks!)
            chunk['hybrid_score'] = min(1.0, chunk['hybrid_score'] + min(0.6, boost))
        
        # Re-sort after aggressive boosting
        chunks.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        # MAXIMUM DIVERSITY - FORCE different chunks for different questions!
        selected = []
        seen_signatures = set()  # Track chunk "signatures" to avoid similar ones
        
        for chunk in chunks:
            if len(selected) >= top_k:
                break
            
            # Create chunk signature (first 100 chars)
            signature = chunk['text'][:100].lower()
            
            # Check if too similar to already selected
            is_too_similar = False
            
            # Check signature similarity
            for seen_sig in seen_signatures:
                if signature in seen_sig or seen_sig in signature:
                    is_too_similar = True
                    break
            
            # Check word overlap (STRICTER: 50% instead of 70%!)
            if not is_too_similar:
                for selected_chunk in selected:
                    chunk_words = set(chunk['text'].lower().split())
                    selected_words = set(selected_chunk['text'].lower().split())
                    overlap = len(chunk_words & selected_words) / max(len(chunk_words), 1)
                    
                    if overlap > 0.5:  # STRICTER! 50% overlap = too similar (was 70%)
                        is_too_similar = True
                        break
            
            # Prioritize chunks with question keywords
            has_question_keywords = any(kw in chunk['text'].lower() for kw in question_keywords)
            
            # Add if: diverse AND (has keywords OR high score)
            if not is_too_similar and (has_question_keywords or chunk['hybrid_score'] > 0.15):
                selected.append(chunk)
                seen_signatures.add(signature)
        
        # If not enough diverse chunks, fill with high-scoring ones anyway
        if len(selected) < top_k // 2:
            for chunk in chunks:
                if len(selected) >= top_k:
                    break
                if chunk not in selected:
                    selected.append(chunk)
        
        return selected


if __name__ == "__main__":
    print("Hybrid Retriever - Semantic + Keyword Matching")


"""
Smart QA Module - Comprehensive Answer Generation with Verification
Combines multiple chunks, validates answers, and ensures accuracy
"""

from typing import List, Dict, Optional, Tuple
import re
import numpy as np


class SmartQA:
    """
    Intelligent QA that combines information from multiple chunks
    and generates comprehensive answers instead of single-word extracts.
    """
    
    def __init__(self, qa_model, embedder):
        """
        Initialize Smart QA system.
        
        Args:
            qa_model: The base QA model for extraction
            embedder: Embedder for similarity calculations
        """
        self.qa_model = qa_model
        self.embedder = embedder
    
    def answer_comprehensive(self, question: str, chunks: List[Dict], 
                           max_answers: int = 3) -> Dict[str, any]:
        """
        Generate comprehensive, VERIFIED answer by analyzing multiple chunks.
        Uses advanced validation and consistency checking for maximum accuracy.
        
        Args:
            question: The question to answer
            chunks: List of relevant text chunks with metadata
            max_answers: Maximum number of answer candidates to consider
            
        Returns:
            Dictionary with verified comprehensive answer and metadata
        """
        if not chunks:
            return {
                'answer': None,
                'confidence': 0.0,
                'is_valid': False,
                'reason': 'No chunks provided'
            }
        
        # Try MAXIMUM chunks and collect ALL possible answers
        answer_candidates = []
        
        for idx, chunk in enumerate(chunks[:20]):  # Try up to 20 chunks for MAXIMUM coverage
            chunk_text = chunk['text']
            
            # Get answer from this chunk
            result = self.qa_model.answer_question(question, chunk_text)
            
            if result.get('answer') and len(result.get('answer', '').strip()) > 5:
                answer_candidates.append({
                    'answer': result['answer'].strip(),
                    'confidence': result['confidence'],
                    'chunk_similarity': chunk.get('similarity_score', 0),
                    'context': chunk_text,
                    'chunk_id': chunk.get('chunk_id', idx),
                    'rank': idx + 1
                })
        
        if not answer_candidates:
            # FALLBACK: If QA extraction fails, return the most relevant chunk's text
            if chunks:
                best_chunk = chunks[0]  # Highest similarity/hybrid score
                # Extract a relevant paragraph (first 500 chars)
                fallback_text = best_chunk['text'][:500].strip()
                
                return {
                    'answer': fallback_text,
                    'confidence': best_chunk.get('similarity_score', 0.5) * 0.8,  # Lower confidence for fallback
                    'chunk_similarity': best_chunk.get('similarity_score', 0.5),
                    'combined_score': best_chunk.get('hybrid_score', best_chunk.get('similarity_score', 0.5)),
                    'consistency_score': 0.5,  # Neutral
                    'is_valid': True,
                    'source_context': best_chunk['text'],
                    'num_chunks_analyzed': len(chunks),
                    'num_answers_found': 0,
                    'word_count': len(fallback_text.split()),
                    'is_fallback': True  # Flag to indicate fallback mode
                }
            
            return {
                'answer': None,
                'confidence': 0.0,
                'is_valid': False,
                'reason': 'No valid answers found in any chunk',
                'chunks_tried': len(chunks)
            }
        
        # ADVANCED SCORING: Multiple factors for accuracy
        for candidate in answer_candidates:
            # Base scores
            conf_score = candidate['confidence']
            sim_score = candidate['chunk_similarity']
            
            # Length quality score (prefer substantial answers, penalize too short/long)
            words = len(candidate['answer'].split())
            length_score = min(1.0, words / 15.0)  # Optimal around 15 words
            if words > 50:  # Penalize overly long answers
                length_score *= 0.8
            
            # Rank bonus (earlier chunks usually more relevant)
            rank_score = 1.0 - (candidate['rank'] * 0.05)  # Small penalty for lower ranks
            rank_score = max(0.5, rank_score)  # Don't penalize too much
            
            # COMBINED SCORE with multiple factors
            candidate['combined_score'] = (
                conf_score * 0.45 +        # Model confidence (most important)
                sim_score * 0.30 +         # Chunk relevance
                length_score * 0.15 +      # Answer quality
                rank_score * 0.10          # Chunk rank
            )
            
            # Add quality metrics
            candidate['length_score'] = length_score
            candidate['word_count'] = words
        
        # Sort by combined score
        answer_candidates.sort(key=lambda x: x['combined_score'], reverse=True)
        
        # VERIFICATION: Check if top answers are consistent
        top_answers = answer_candidates[:min(3, len(answer_candidates))]
        consistency_score = self._check_answer_consistency(top_answers)
        
        # Get best answer
        best = answer_candidates[0]
        
        # Enhance the answer if it's too short
        answer_text = best['answer']
        
        # If answer is short, try to expand it with context
        if best['word_count'] < 8:
            expanded = self._expand_short_answer(
                answer_text, 
                best['context'], 
                question
            )
            # Only use expanded if significantly better
            if len(expanded.split()) > best['word_count'] * 1.5:
                answer_text = expanded
        
        # FINAL CONFIDENCE ADJUSTMENT based on consistency
        # Don't reject, just adjust confidence based on consistency
        final_confidence = best['confidence'] * (0.8 + consistency_score * 0.2)
        
        # NEVER reject - always show the answer with metrics
        # Users can judge reliability based on confidence and consistency scores
        
        return {
            'answer': answer_text,
            'confidence': final_confidence,
            'raw_confidence': best['confidence'],
            'chunk_similarity': best['chunk_similarity'],
            'combined_score': best['combined_score'],
            'consistency_score': consistency_score,
            'is_valid': True,
            'source_context': best['context'],
            'all_candidates': answer_candidates[:5],  # Top 5 for reference
            'num_chunks_analyzed': len(chunks),
            'num_answers_found': len(answer_candidates),
            'word_count': len(answer_text.split()),
            'is_fallback': False
        }
    
    
    def _check_answer_consistency(self, candidates: List[Dict]) -> float:
        """
        Check if multiple answer candidates are consistent with each other.
        Higher score = more consistent = more reliable.
        
        Args:
            candidates: List of answer candidate dictionaries
            
        Returns:
            Consistency score (0.0 to 1.0)
        """
        if len(candidates) <= 1:
            return 0.5  # Neutral if only one answer
        
        # Check if answers contain similar key terms
        all_answers = [c['answer'].lower() for c in candidates]
        
        # Extract key words (ignore common words)
        common_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or'}
        
        key_terms = []
        for answer in all_answers:
            words = set(answer.split()) - common_words
            key_terms.append(words)
        
        # Calculate overlap between top answers
        if len(key_terms) < 2:
            return 0.5
        
        # Check overlap between first and other top answers
        first_terms = key_terms[0]
        overlaps = []
        
        for other_terms in key_terms[1:]:
            if len(first_terms) > 0 and len(other_terms) > 0:
                overlap = len(first_terms & other_terms) / max(len(first_terms), len(other_terms))
                overlaps.append(overlap)
        
        if not overlaps:
            return 0.5
        
        # Average overlap is consistency score
        consistency = np.mean(overlaps)
        
        # Boost if answers are very similar (high confidence)
        if consistency > 0.6:
            consistency = min(1.0, consistency * 1.2)
        
        return float(consistency)
    
    def _expand_short_answer(self, short_answer: str, context: str, 
                            question: str) -> str:
        """
        Intelligently expand a short answer by including surrounding context.
        Uses sentence boundaries and relevance to create comprehensive answers.
        
        Args:
            short_answer: The short extracted answer
            context: Full context paragraph
            question: Original question
            
        Returns:
            Expanded answer with more detail and context
        """
        # Find the answer in context
        answer_lower = short_answer.lower()
        context_lower = context.lower()
        
        if answer_lower not in context_lower:
            return short_answer
        
        # Split context into sentences
        sentences = re.split(r'(?<=[.!?])\s+', context)
        
        # Find sentence(s) containing the answer
        answer_sentences = []
        for sentence in sentences:
            if short_answer.lower() in sentence.lower():
                answer_sentences.append(sentence.strip())
        
        if not answer_sentences:
            return short_answer
        
        # Start with the sentence containing the answer
        main_sentence = answer_sentences[0]
        
        # Try to add surrounding sentences for better context
        main_idx = sentences.index(main_sentence) if main_sentence in sentences else -1
        
        if main_idx >= 0:
            # Get surrounding sentences
            start_idx = max(0, main_idx - 1)  # One sentence before
            end_idx = min(len(sentences), main_idx + 2)  # One sentence after
            
            surrounding = sentences[start_idx:end_idx]
            expanded = ' '.join(s.strip() for s in surrounding)
            
            # Only use expanded version if it's substantially better and not too long
            words_in_expanded = len(expanded.split())
            if words_in_expanded <= 50 and words_in_expanded > len(short_answer.split()) * 2:
                return expanded
        
        # If that didn't work well, just use the main sentence
        if len(main_sentence.split()) > len(short_answer.split()) * 1.5:
            return main_sentence
        
        return short_answer
    
    def format_answer(self, answer: str, question: str) -> str:
        """
        Format the answer to be more readable and comprehensive.
        
        Args:
            answer: Raw answer text
            question: Original question
            
        Returns:
            Formatted answer
        """
        # Remove extra whitespace
        answer = ' '.join(answer.split())
        
        # Capitalize first letter
        if answer and answer[0].islower():
            answer = answer[0].upper() + answer[1:]
        
        # Ensure proper ending
        if answer and answer[-1] not in ['.', '!', '?']:
            answer += '.'
        
        return answer


if __name__ == "__main__":
    print("Smart QA Module - Comprehensive Answer Generation")


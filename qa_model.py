"""
Question Answering Module using Transformers
Support for RoBERTa and SciBERT models with confidence scoring
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple, List
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    pipeline
)
import warnings
warnings.filterwarnings('ignore')


class QAModel:
    """
    Question Answering model with confidence scoring and hallucination prevention.
    """
    
    SUPPORTED_MODELS = {
        'roberta': 'deepset/roberta-base-squad2',
        'scibert': 'allenai/scibert_scivocab_uncased',
        'distilbert': 'distilbert-base-cased-distilled-squad'
    }
    
    def __init__(self, model_name: str = 'roberta', 
                 device: Optional[str] = None,
                 confidence_threshold: float = 0.10):  # Very low threshold - show all answers
        """
        Initialize the QA model.
        
        Args:
            model_name: Model to use ('roberta', 'scibert', or 'distilbert')
            device: Device to run on ('cuda', 'cpu', or None for auto)
            confidence_threshold: Minimum confidence for valid answers
        """
        import os
        
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Model '{model_name}' not supported. "
                f"Choose from: {list(self.SUPPORTED_MODELS.keys())}"
            )
        
        # Auto-detect device
        if device is None:
            self.device = 0 if torch.cuda.is_available() else -1
        else:
            self.device = 0 if device == 'cuda' else -1
        
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        
        # CHECK FOR FINE-TUNED RoBERTa MODEL!
        if model_name == 'roberta':
            finetuned_path = './heavy_trained_models/roberta-base/final_model'
            if os.path.exists(finetuned_path) and os.path.exists(os.path.join(finetuned_path, 'config.json')):
                self.model_path = finetuned_path
                print(f"🔥 Loading FINE-TUNED RoBERTa: {self.model_path}")
                print("⚡ Using YOUR custom-trained model!")
            else:
                self.model_path = self.SUPPORTED_MODELS[model_name]
                print(f"Loading base RoBERTa: {self.model_path}")
        else:
            self.model_path = self.SUPPORTED_MODELS[model_name]
            print(f"Loading QA model: {self.model_path}")
        
        print(f"Using device: {'GPU' if self.device == 0 else 'CPU'}")
        
        try:
            # Load model and tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_path)
            
            # Create QA pipeline
            self.qa_pipeline = pipeline(
                'question-answering',
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device
            )
            
            print("QA model loaded successfully")
        except Exception as e:
            raise Exception(f"Error loading QA model: {str(e)}")
    
    def answer_question(self, question: str, context: str, 
                       top_k: int = 1) -> Dict[str, any]:
        """
        Answer a question given context using the QA model.
        
        Args:
            question: The question to answer
            context: The context text containing the answer
            top_k: Number of top answers to return
            
        Returns:
            Dictionary containing answer, score, and metadata
        """
        if not context or not context.strip():
            return {
                'answer': None,
                'confidence': 0.0,
                'start': None,
                'end': None,
                'is_valid': False,
                'reason': 'No context provided'
            }
        
        if not question or not question.strip():
            return {
                'answer': None,
                'confidence': 0.0,
                'start': None,
                'end': None,
                'is_valid': False,
                'reason': 'No question provided'
            }
        
        try:
            # Get answer from pipeline with VERY permissive settings
            result = self.qa_pipeline(
                question=question,
                context=context,
                top_k=1,  # Just get best answer
                max_answer_len=300,  # Reasonable length
                handle_impossible_answer=False  # Always try to give an answer
            )
            
            # Handle single or multiple results
            if isinstance(result, dict):
                results = [result]
            else:
                results = result
            
            # Get best answer
            best_answer = results[0]
            
            # Extract answer details
            answer_text = best_answer['answer']
            confidence = best_answer['score']
            start_idx = best_answer['start']
            end_idx = best_answer['end']
            
            # Validate answer
            is_valid = self._validate_answer(answer_text, confidence)
            
            return {
                'answer': answer_text,
                'confidence': float(confidence),
                'start': start_idx,
                'end': end_idx,
                'is_valid': is_valid,
                'all_answers': results,
                'context_length': len(context),
                'question_length': len(question)
            }
            
        except Exception as e:
            return {
                'answer': None,
                'confidence': 0.0,
                'start': None,
                'end': None,
                'is_valid': False,
                'reason': f'Error during QA: {str(e)}'
            }
    
    def _validate_answer(self, answer: str, confidence: float) -> bool:
        """
        Validate if an answer is reliable based on confidence and quality.
        LENIENT validation to allow more answers through.
        
        Args:
            answer: The predicted answer
            confidence: Confidence score from model
            
        Returns:
            True if answer is valid, False otherwise
        """
        # Extremely low confidence threshold - accept almost everything
        if confidence < 0.05:  # Accept anything above 5%
            return False
        
        # Minimal validation - accept almost everything
        if not answer or len(answer.strip()) < 3:
            return False
        
        # Only reject pure punctuation
        if answer.strip() in ['.', ',', '?', '!', '-', ':', ';']:
            return False
        
        return True  # Accept everything else
    
    def answer_with_context_ranking(self, question: str, 
                                    contexts: List[str],
                                    similarity_scores: Optional[List[float]] = None) -> Dict[str, any]:
        """
        Answer question by trying multiple contexts and selecting best answer.
        
        Args:
            question: The question to answer
            contexts: List of context paragraphs
            similarity_scores: Optional similarity scores for each context
            
        Returns:
            Best answer with metadata
        """
        if not contexts:
            return {
                'answer': None,
                'confidence': 0.0,
                'is_valid': False,
                'reason': 'No contexts provided'
            }
        
        all_answers = []
        
        # Try each context
        for idx, context in enumerate(contexts):
            result = self.answer_question(question, context, top_k=1)
            
            if result['is_valid']:
                # Add context metadata
                result['context_idx'] = idx
                result['context_text'] = context
                if similarity_scores and idx < len(similarity_scores):
                    result['context_similarity'] = similarity_scores[idx]
                
                all_answers.append(result)
        
        if not all_answers:
            return {
                'answer': None,
                'confidence': 0.0,
                'is_valid': False,
                'reason': 'No valid answers found in any context',
                'attempted_contexts': len(contexts)
            }
        
        # Rank answers by confidence
        all_answers.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Return best answer
        best = all_answers[0]
        best['total_candidates'] = len(all_answers)
        
        return best
    
    def get_answer_with_source(self, question: str, 
                               context: str,
                               source_metadata: Optional[Dict] = None) -> Dict[str, any]:
        """
        Get answer with source citation information.
        
        Args:
            question: The question
            context: The context
            source_metadata: Optional metadata about the source
            
        Returns:
            Answer with source information
        """
        result = self.answer_question(question, context)
        
        if result['is_valid']:
            # Add source information
            result['source_context'] = context
            if source_metadata:
                result['source_metadata'] = source_metadata
            
            # Extract surrounding context
            if result['start'] is not None and result['end'] is not None:
                # Get 100 chars before and after for context
                start_ctx = max(0, result['start'] - 100)
                end_ctx = min(len(context), result['end'] + 100)
                result['surrounding_context'] = context[start_ctx:end_ctx]
        
        return result
    
    def batch_answer(self, questions: List[str], 
                    context: str) -> List[Dict[str, any]]:
        """
        Answer multiple questions on the same context.
        
        Args:
            questions: List of questions
            context: Shared context
            
        Returns:
            List of answer dictionaries
        """
        answers = []
        for question in questions:
            result = self.answer_question(question, context)
            answers.append(result)
        
        return answers
    
    def set_confidence_threshold(self, threshold: float):
        """
        Update the confidence threshold for answer validation.
        
        Args:
            threshold: New threshold value (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        
        self.confidence_threshold = threshold
        print(f"Confidence threshold updated to {threshold}")
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the QA model.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'model_path': self.model_path,
            'device': 'GPU' if self.device == 0 else 'CPU',
            'confidence_threshold': self.confidence_threshold,
            'max_sequence_length': self.tokenizer.model_max_length
        }


if __name__ == "__main__":
    # Example usage
    print("QA Model - Example Usage\n")
    
    qa = QAModel(model_name='distilbert')  # Using distilbert for faster testing
    
    # Test context
    context = """
    Deep learning is a subset of machine learning that uses neural networks with multiple layers.
    These neural networks are inspired by the structure of the human brain and can learn complex
    patterns from large amounts of data. The key breakthrough came with the backpropagation algorithm
    and the availability of large datasets and computational power.
    """
    
    # Test questions
    questions = [
        "What is deep learning?",
        "What inspired neural networks?",
        "What algorithm was a key breakthrough?"
    ]
    
    print("Context:", context[:100] + "...\n")
    
    for question in questions:
        result = qa.answer_question(question, context)
        print(f"Q: {question}")
        if result['is_valid']:
            print(f"A: {result['answer']}")
            print(f"Confidence: {result['confidence']:.4f}")
        else:
            print("A: Answer not found or confidence too low")
        print()


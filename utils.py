"""
Utility functions for the Research Paper QA System
"""

import os
import hashlib
from typing import Dict, List, Optional
from pathlib import Path
import json


def get_file_hash(file_path: str) -> str:
    """
    Generate MD5 hash of a file for caching purposes.
    
    Args:
        file_path: Path to the file
        
    Returns:
        MD5 hash string
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_qa_history(question: str, answer: Dict, file_path: str = "qa_history.json"):
    """
    Save question-answer pairs to a JSON file for history.
    
    Args:
        question: The question asked
        answer: Answer dictionary with metadata
        file_path: Path to save history
    """
    # Load existing history
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    else:
        history = []
    
    # Add new entry
    entry = {
        'question': question,
        'answer': answer.get('answer'),
        'confidence': answer.get('confidence'),
        'timestamp': str(Path(file_path).stat().st_mtime)
    }
    
    history.append(entry)
    
    # Save updated history
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def load_qa_history(file_path: str = "qa_history.json") -> List[Dict]:
    """
    Load question-answer history from JSON file.
    
    Args:
        file_path: Path to history file
        
    Returns:
        List of QA entries
    """
    if not os.path.exists(file_path):
        return []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_confidence(confidence: float) -> str:
    """
    Format confidence score with color coding.
    
    Args:
        confidence: Confidence score (0-1)
        
    Returns:
        Formatted string with emoji indicator
    """
    if confidence >= 0.7:
        return f"🟢 High ({confidence:.1%})"
    elif confidence >= 0.4:
        return f"🟡 Medium ({confidence:.1%})"
    else:
        return f"🔴 Low ({confidence:.1%})"


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """
    Truncate text to maximum length with suffix.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def estimate_tokens(text: str) -> int:
    """
    Estimate number of tokens in text (rough approximation).
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    # Rough approximation: 1 token ≈ 4 characters
    return len(text) // 4


def clean_answer(answer: str) -> str:
    """
    Clean and format the answer text.
    
    Args:
        answer: Raw answer text
        
    Returns:
        Cleaned answer
    """
    # Remove extra whitespace
    answer = ' '.join(answer.split())
    
    # Capitalize first letter
    if answer and answer[0].islower():
        answer = answer[0].upper() + answer[1:]
    
    # Ensure proper ending punctuation
    if answer and answer[-1] not in ['.', '!', '?']:
        answer += '.'
    
    return answer


def validate_file_type(filename: str, allowed_types: List[str] = ['pdf', 'docx', 'txt']) -> bool:
    """
    Validate if file type is supported.
    
    Args:
        filename: Name of the file
        allowed_types: List of allowed extensions
        
    Returns:
        True if valid, False otherwise
    """
    extension = filename.split('.')[-1].lower()
    return extension in allowed_types


def get_file_size_mb(file_path: str) -> float:
    """
    Get file size in megabytes.
    
    Args:
        file_path: Path to file
        
    Returns:
        File size in MB
    """
    return os.path.getsize(file_path) / (1024 * 1024)


def highlight_answer_in_context(context: str, answer: str, 
                                start_idx: int, end_idx: int) -> str:
    """
    Highlight the answer within the context using markdown.
    
    Args:
        context: Full context text
        answer: Answer text
        start_idx: Start index of answer in context
        end_idx: End index of answer in context
        
    Returns:
        Context with highlighted answer
    """
    if start_idx is None or end_idx is None:
        return context
    
    before = context[:start_idx]
    highlighted = f"**{context[start_idx:end_idx]}**"
    after = context[end_idx:]
    
    return before + highlighted + after


def create_summary_stats(chunks: List[Dict]) -> Dict:
    """
    Create summary statistics for document chunks.
    
    Args:
        chunks: List of document chunks
        
    Returns:
        Dictionary with statistics
    """
    if not chunks:
        return {}
    
    total_chunks = len(chunks)
    total_chars = sum(chunk.get('length', 0) for chunk in chunks)
    total_words = sum(chunk.get('word_count', 0) for chunk in chunks)
    avg_chunk_size = total_chars / total_chunks if total_chunks > 0 else 0
    
    return {
        'total_chunks': total_chunks,
        'total_characters': total_chars,
        'total_words': total_words,
        'average_chunk_size': avg_chunk_size,
        'estimated_tokens': estimate_tokens(' '.join(c.get('text', '') for c in chunks))
    }


if __name__ == "__main__":
    # Test utilities
    print("Utility Functions - Test")
    
    # Test confidence formatting
    print("\nConfidence Formatting:")
    print(format_confidence(0.85))
    print(format_confidence(0.55))
    print(format_confidence(0.25))
    
    # Test text truncation
    long_text = "This is a very long text that needs to be truncated for display purposes."
    print(f"\nTruncated: {truncate_text(long_text, 30)}")
    
    # Test token estimation
    sample_text = "Deep learning has revolutionized natural language processing in recent years."
    print(f"\nEstimated tokens: {estimate_tokens(sample_text)}")
    
    # Test file validation
    print(f"\nValid PDF: {validate_file_type('paper.pdf')}")
    print(f"Valid JPG: {validate_file_type('image.jpg')}")



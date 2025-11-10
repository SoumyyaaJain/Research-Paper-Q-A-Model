"""
Paper Reader Module - Document Processing & Text Extraction
Handles PDF, DOCX, and TXT files with intelligent chunking
"""

import re
import fitz  # PyMuPDF
import docx2txt
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')


class SimpleTextSplitter:
    """
    Simple text splitter that creates overlapping chunks.
    Replacement for LangChain's RecursiveCharacterTextSplitter.
    """
    
    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 200):
        """
        Initialize text splitter.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to split
            
        Returns:
            List of text chunks
        """
        if not text or len(text) == 0:
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # Get chunk
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary if possible
            if end < text_length:
                # Look for sentence endings in the last 100 characters
                last_part = chunk[-100:] if len(chunk) > 100 else chunk
                sentence_ends = [i for i, char in enumerate(last_part) if char in '.!?\n']
                
                if sentence_ends:
                    # Break at last sentence
                    last_sentence_end = sentence_ends[-1]
                    actual_end = start + len(chunk) - len(last_part) + last_sentence_end + 1
                    chunk = text[start:actual_end]
                    end = actual_end
            
            chunks.append(chunk.strip())
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Avoid infinite loop
            if start <= end - self.chunk_size + 1:
                start = end - self.chunk_overlap
            
            if start >= text_length:
                break
        
        return [c for c in chunks if len(c.strip()) > 0]


class PaperReader:
    """
    Document reader that extracts and processes text from research papers.
    Supports PDF, DOCX, and TXT formats.
    """
    
    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 200):
        """
        Initialize paper reader.
        
        Args:
            chunk_size: Size of text chunks (in characters)
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = SimpleTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def read_pdf(self, file_path: str) -> str:
        """
        Extract text from PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Extracted text
        """
        try:
            doc = fitz.open(file_path)
            text = ""
            
            for page in doc:
                text += page.get_text()
            
            doc.close()
            return text
        
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
    
    def read_docx(self, file_path: str) -> str:
        """
        Extract text from DOCX file.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            Extracted text
        """
        try:
            text = docx2txt.process(file_path)
            return text
        
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
    
    def read_txt(self, file_path: str) -> str:
        """
        Read text from TXT file.
        
        Args:
            file_path: Path to TXT file
            
        Returns:
            File text
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            return text
        
        except Exception as e:
            raise Exception(f"Error reading TXT: {str(e)}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text by removing unwanted elements.
        IMPROVED: Now removes reference sections to avoid citation retrieval!
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # REMOVE REFERENCE SECTIONS - they cause bad retrieval!
        # Look for common reference section patterns
        reference_patterns = [
            r'\n\s*References\s*\n.*$',
            r'\n\s*REFERENCES\s*\n.*$',
            r'\n\s*Bibliography\s*\n.*$',
            r'\n\s*BIBLIOGRAPHY\s*\n.*$',
            r'\n\s*Works Cited\s*\n.*$',
        ]
        
        for pattern in reference_patterns:
            text = re.sub(pattern, '\n', text, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove citation patterns like "Author (Year)" that clutter text
        text = re.sub(r'\([A-Z][a-z]+(?:\s+et\s+al\.)?,?\s+\d{4}\)', '', text)
        
        # Remove multiple newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove multiple spaces
        text = re.sub(r' +', ' ', text)
        
        # Remove page numbers (standalone numbers)
        text = re.sub(r'\n\d+\n', '\n', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,;:!?\-\(\)\[\]\"\'\/]', '', text)
        
        # Remove hyphenated line breaks
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def process_document(self, file_path: str, file_type: str) -> Dict:
        """
        Process a document: extract, clean, and chunk text.
        
        Args:
            file_path: Path to document
            file_type: Type of document ('pdf', 'docx', or 'txt')
            
        Returns:
            Dictionary with processed document data
        """
        # Extract text based on file type
        if file_type.lower() == 'pdf':
            raw_text = self.read_pdf(file_path)
        elif file_type.lower() in ['docx', 'doc']:
            raw_text = self.read_docx(file_path)
        elif file_type.lower() == 'txt':
            raw_text = self.read_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        # Clean text
        cleaned_text = self.clean_text(raw_text)
        
        # Split into chunks
        chunks = self.text_splitter.split_text(cleaned_text)
        
        # Create chunk metadata
        chunk_data = []
        for i, chunk in enumerate(chunks):
            chunk_data.append({
                'chunk_id': i,
                'text': chunk,
                'length': len(chunk),
                'word_count': len(chunk.split())
            })
        
        return {
            'file_type': file_type,
            'raw_text': raw_text,
            'full_text': cleaned_text,
            'chunks': chunk_data,
            'total_chunks': len(chunk_data),
            'total_length': len(cleaned_text),
            'total_words': len(cleaned_text.split())
        }
    
    def get_chunk_stats(self, processed_doc: Dict) -> Dict:
        """
        Get statistics about document chunks.
        
        Args:
            processed_doc: Processed document dictionary
            
        Returns:
            Statistics dictionary
        """
        chunks = processed_doc['chunks']
        
        if not chunks:
            return {
                'total_chunks': 0,
                'avg_chunk_length': 0,
                'min_chunk_length': 0,
                'max_chunk_length': 0
            }
        
        lengths = [c['length'] for c in chunks]
        
        return {
            'total_chunks': len(chunks),
            'avg_chunk_length': sum(lengths) / len(lengths),
            'min_chunk_length': min(lengths),
            'max_chunk_length': max(lengths),
            'total_length': sum(lengths)
        }


if __name__ == "__main__":
    print("Paper Reader Module - Document Processing")
    print("Supports PDF, DOCX, and TXT files")
    print(f"Default chunk size: 1024 characters")
    print(f"Default overlap: 200 characters")

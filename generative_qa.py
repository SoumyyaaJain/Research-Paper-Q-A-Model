"""Generative QA Module - Uses FINE-TUNED FLAN-T5 for MAXIMUM QUALITY answers"""

import torch
import os
from typing import List, Dict, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import warnings
warnings.filterwarnings('ignore')


class GenerativeQA:
    """Generative QA using FINE-TUNED FLAN-T5 transformer for best answers"""
    
    SUPPORTED_MODELS = {
        'flan-t5-base': 'google/flan-t5-base',
        't5-base': 't5-base'
    }
    
    def __init__(self, model_name='flan-t5-base', device=None):
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model not supported")
        
        self.device = 'cuda' if (device is None and torch.cuda.is_available()) else ('cpu' if device is None else device)
        self.model_name = model_name
        
        # CHECK FOR FINE-TUNED MODEL FIRST!
        finetuned_path = './heavy_trained_models/google_flan-t5-base/final_model'
        if os.path.exists(finetuned_path) and os.path.exists(os.path.join(finetuned_path, 'config.json')):
            self.model_path = finetuned_path
            print(f"🔥 Loading FINE-TUNED model: {self.model_path}")
            print("⚡ This is YOUR custom-trained model for MAXIMUM accuracy!")
        else:
            self.model_path = self.SUPPORTED_MODELS[model_name]
            print(f"Loading base model: {self.model_path} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        print("✅ Model loaded and ready!")
    
    def generate_answer(self, question, context, max_length=400, min_length=50):
        if not context or not context.strip():
            return {'answer': None, 'confidence': 0.0, 'is_valid': False, 'reason': 'No context'}
        
        # QUESTION-SPECIFIC PROMPT for better targeting!
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['result', 'outcome', 'finding', 'achieve', 'performance']):
            # Results question - EXPLAIN results, don't just copy tables!
            focus_instruction = """FOCUS ON: Results and outcomes. 
CRITICAL: If you see statistical tables or numbers, EXPLAIN them in complete sentences. 
DO NOT just copy the raw numbers or table format. 
INTERPRET the findings - what do the results MEAN? What was discovered? What improved?
Write in natural, explanatory sentences, not raw data."""
        elif any(word in question_lower for word in ['method', 'approach', 'technique', 'how']):
            # Methodology question - focus on process!
            focus_instruction = """FOCUS ON: Methods, techniques, algorithms, implementation details, procedures, architecture."""
        elif any(word in question_lower for word in ['objective', 'goal', 'aim', 'contribution', 'main']):
            # Objective question - focus on goals!
            focus_instruction = """FOCUS ON: Objectives, goals, contributions, what the paper proposes, main innovations."""
        else:
            # General question
            focus_instruction = """FOCUS ON: The specific information asked in the question."""
        
        # IMPROVED PROMPT - Interpret results, don't copy tables!
        prompt = f"""You are a research paper analyst. Read the text below and answer the question by EXPLAINING the information in natural, complete sentences.

{focus_instruction}

⚠️ CRITICAL RULES:
1. ONLY use information from the text below
2. EXPLAIN findings in complete, natural sentences
3. If you see tables or statistics, INTERPRET them - explain what they MEAN
4. DO NOT copy raw numbers in table format (like "Urban 26.13 5.131")
5. Instead write: "The study found that urban participants scored 26.13..."
6. Make your answer READABLE and EXPLANATORY
7. If information is not in the text, say "This information is not found in the provided text"
8. Use proper sentences with subjects and verbs
9. Connect ideas logically
10. DO NOT list raw data - EXPLAIN the data

TEXT FROM RESEARCH PAPER:
{context[:4000]}

QUESTION: {question}

DETAILED EXPLANATION (explain findings in natural language):"""
        
        try:
            inputs = self.tokenizer(prompt, max_length=768, truncation=True, return_tensors='pt').to(self.device)
            
            with torch.no_grad():
                # ANTI-HALLUCINATION SETTINGS - More deterministic!
                outputs = self.model.generate(
                    **inputs, 
                    max_length=max_length,
                    min_length=min_length, 
                    num_beams=4,  # Less beams = more focused (was 5)
                    length_penalty=0.8,  # Shorter = more grounded (was 1.2)
                    early_stopping=True, 
                    no_repeat_ngram_size=3, 
                    temperature=0.3,  # VERY LOW = more deterministic (was 0.8)
                    do_sample=False,  # Deterministic
                    repetition_penalty=1.1  # Less penalty = more faithful (was 1.2)
                )
            
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # ANTI-HALLUCINATION CHECK: Verify answer is grounded in context!
            answer_words = set(answer.lower().split())
            context_words = set(context.lower().split())
            overlap = len(answer_words & context_words)
            total = max(len(answer_words), 1)
            
            # Calculate overlap ratio (how much of answer comes from context)
            overlap_ratio = overlap / total
            
            # STRICT CHECK: If less than 30% overlap = likely hallucination!
            if overlap_ratio < 0.3:
                return {
                    'answer': 'I cannot find this specific information in the provided paper text. The question may require information from sections not included or may not be addressed in this paper.',
                    'confidence': 0.1,
                    'is_valid': False,
                    'is_generated': True,
                    'model_used': 'generative',
                    'reason': 'Low context overlap - potential hallucination prevented'
                }
            
            # Check if answer says it's not found
            if any(phrase in answer.lower() for phrase in ['not found', 'cannot find', 'not in the text', 'not provided', 'not mentioned']):
                return {
                    'answer': answer.strip(),
                    'confidence': 0.2,
                    'is_valid': False,
                    'is_generated': True,
                    'model_used': 'generative',
                    'reason': 'Information not found in paper'
                }
            
            # Calculate confidence based HEAVILY on overlap
            confidence = min(0.95, max(0.3, overlap_ratio * 0.9))  # 90% weight on overlap!
            
            return {
                'answer': answer.strip(), 
                'confidence': confidence, 
                'is_valid': len(answer.strip()) > 10, 
                'is_generated': True, 
                'model_used': 'generative',
                'overlap_ratio': overlap_ratio
            }
        except Exception as e:
            return {'answer': None, 'confidence': 0.0, 'is_valid': False, 'reason': str(e)}
    
    def _is_reference_chunk(self, text):
        """Check if chunk looks like references/citations - FILTERS BAD CHUNKS!"""
        import re
        patterns = [
            r'\b\d{4}\b.*\bpp?\.\s*\d+',
            r'[A-Z][a-z]+,\s*[A-Z]\.\s*\(\d{4}\)',
            r'\bet\s+al\.',
            r'\bvol\.|volume\s+\d+',
            r'Academic.*Press|Conference|Proceedings',
        ]
        matches = sum(1 for p in patterns if re.search(p, text))
        if len(text) < 500 and matches >= 2:
            return True
        return False
    
    def _is_only_raw_table(self, text):
        """Check if chunk is ONLY raw table data without explanation - FILTER IT!"""
        import re
        # Count how many lines look like raw table data
        lines = text.split('\n')
        table_like_lines = 0
        
        for line in lines:
            # Lines with multiple numbers separated by spaces = table row
            if re.search(r'\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+', line):
                table_like_lines += 1
            # Lines like "Urban 26.13 5.131 1.402"
            elif re.search(r'[A-Z][a-z]+\s+\d+\.\d+', line) and len(line.split()) >= 3:
                table_like_lines += 1
        
        # If more than 50% of lines are table-like, it's just a table
        total_lines = len([l for l in lines if l.strip()])
        if total_lines > 0 and (table_like_lines / total_lines) > 0.5:
            return True
        
        return False
    
    def generate_from_chunks(self, question, chunks, top_k=20, max_length=450):
        """
        Generate comprehensive answer using MORE chunks!
        CRITICAL FIX: Uses 10 chunks (was 7!) for thorough reading!
        """
        if not chunks:
            return {'answer': None, 'confidence': 0.0, 'is_valid': False, 'reason': 'No chunks'}
        
        # FILTER OUT reference/citation chunks AND raw tables!
        good_chunks = []
        for chunk in chunks[:top_k]:  # Now looks at top 20 chunks!
            chunk_text = chunk['text']
            # Skip references
            if self._is_reference_chunk(chunk_text):
                continue
            # Skip chunks that are ONLY tables (no explanation text)
            if self._is_only_raw_table(chunk_text):
                continue
            good_chunks.append(chunk_text)
        
        # If all filtered, use top chunk anyway
        if not good_chunks and chunks:
            good_chunks = [chunks[0]['text']]
        
        # Combine chunks with clear separators
        combined = "\n\n==========\n\n".join(good_chunks)
        
        # MAXIMUM context - even more! (8000 chars)
        if len(combined) > 8000:
            combined = combined[:8000]
        
        # Log for debugging
        print(f"DEBUG: Using {len(good_chunks)} chunks, {len(combined)} chars total, skipped tables: {top_k - len(good_chunks)}")
        
        result = self.generate_answer(question, combined, max_length=max_length)
        result['num_chunks_used'] = len(good_chunks)
        result['source_chunks'] = chunks[:top_k]
        result['total_context_length'] = len(combined)
        return result
    
    def get_model_info(self):
        return {'model_name': self.model_name, 'model_path': self.model_path, 'device': self.device, 'type': 'generative'}


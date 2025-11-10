"""
Research Paper Question Answering System
Streamlit Web Application
"""

import streamlit as st
import os
import tempfile
import time
from pathlib import Path

# Import custom modules
from paper_reader import PaperReader
from embedder import DocumentEmbedder
from retriever import FAISSRetriever
from qa_model import QAModel
from smart_qa import SmartQA
from hybrid_retriever import HybridRetriever
from generative_qa import GenerativeQA  # AI-powered answer generation!


# Page configuration
st.set_page_config(
    page_title="Research Paper QA System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    .answer-box {
        background-color: #E3F2FD;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1E88E5;
        margin: 1rem 0;
    }
    .context-box {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    .confidence-high {
        color: #4CAF50;
        font-weight: bold;
    }
    .confidence-medium {
        color: #FF9800;
        font-weight: bold;
    }
    .confidence-low {
        color: #F44336;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load ALL models including GENERATIVE AI for natural answers."""
    with st.spinner("Loading AI models... (30-60 seconds on first run)"):
        # 1. Embedder for semantic search
        embedder = DocumentEmbedder(model_name='mpnet')
        
        # 2. Extractive QA (fallback)
        qa_model = QAModel(model_name='roberta', confidence_threshold=0.05)
        smart_qa = SmartQA(qa_model, embedder)
        
        # 3. GENERATIVE QA - THE KEY FOR AI-LIKE ANSWERS!
        try:
            generative_qa = GenerativeQA(model_name='flan-t5-base')
        except Exception as e:
            st.warning(f"Generative model loading issue: {e}")
            generative_qa = None
    
    return embedder, qa_model, smart_qa, generative_qa


def process_uploaded_file(uploaded_file, reader):
    """Process the uploaded file and return processed document."""
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    try:
        # Determine file type
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        # Process document
        with st.spinner("Extracting and processing text..."):
            processed_doc = reader.process_document(tmp_file_path, file_extension)
        
        return processed_doc
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)


def get_confidence_class(confidence: float) -> str:
    """Get CSS class based on confidence level."""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"


def main():
    # Header
    st.markdown('<div class="main-header">📚 Research Paper Question Answering System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload research papers and ask questions</div>', unsafe_allow_html=True)
    
    # Sidebar - Configuration (Simplified)
    with st.sidebar:
        st.header("⚙️ System Info")
        
        st.markdown("### 🤖 AI Models")
        st.info(
            "**Embedding Model:**\n"
            "all-mpnet-base-v2\n"
            "(High accuracy semantic search)\n\n"
            "**QA Model:**\n"
            "deepset/roberta-base-squad2\n"
            "(State-of-the-art question answering)"
        )
        
        st.markdown("### ⚙️ Advanced System")
        st.success(
            "✅ **RETRIEVES 50 CHUNKS** from paper!\n"
            "✅ **USES 20 CHUNKS** for generation!\n"
            "✅ **8000 chars context** (MAXIMUM!)\n"
            "✅ **EXPLAINS results** - not raw tables!\n"
            "✅ **ANTI-HALLUCINATION**: 30% overlap check!\n"
            "✅ **FINE-TUNED FLAN-T5**: Custom trained!\n"
            "✅ Filters out table-only chunks\n"
            "✅ Natural language explanations\n"
            "✅ Question-specific interpretation!"
        )
        
        st.markdown("---")
        st.markdown("### 📚 About")
        st.info(
            "This system uses state-of-the-art Deep Learning:\n\n"
            "**NLP Concepts:**\n"
            "• Semantic embeddings (768-dim vectors)\n"
            "• Transformer models (RoBERTa + FLAN-T5)\n"
            "• Sequence-to-sequence generation\n"
            "• Attention mechanisms\n\n"
            "**Process:**\n"
            "• Reads ENTIRE paper\n"
            "• Understands context deeply\n"
            "• GENERATES natural answers\n"
            "• Like ChatGPT for research papers!"
        )
    
    # Initialize session state
    if 'processed_doc' not in st.session_state:
        st.session_state.processed_doc = None
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'embedder' not in st.session_state:
        st.session_state.embedder = None
    if 'qa_model' not in st.session_state:
        st.session_state.qa_model = None
    if 'smart_qa' not in st.session_state:
        st.session_state.smart_qa = None
    if 'generative_qa' not in st.session_state:
        st.session_state.generative_qa = None
    if 'hybrid_retriever' not in st.session_state:
        st.session_state.hybrid_retriever = None
    if 'embedded_chunks' not in st.session_state:
        st.session_state.embedded_chunks = None
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📄 Upload Research Paper")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'docx', 'txt'],
            help="Upload a research paper in PDF, DOCX, or TXT format"
        )
        
        if uploaded_file is not None:
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            
            # Display file info
            file_size = len(uploaded_file.getvalue()) / 1024  # KB
            st.info(f"📊 File size: {file_size:.2f} KB")
            
            # Process button
            if st.button("🔄 Process Document", type="primary", use_container_width=True):
                try:
                    # Load ALL models (including generative!)
                    embedder, qa_model, smart_qa, generative_qa = load_models()
                    st.session_state.embedder = embedder
                    st.session_state.qa_model = qa_model
                    st.session_state.smart_qa = smart_qa
                    st.session_state.generative_qa = generative_qa
                    
                    # Initialize reader with LARGE chunks and HIGH overlap for comprehensive coverage
                    reader = PaperReader(chunk_size=1024, chunk_overlap=200)
                    
                    # Process document
                    processed_doc = process_uploaded_file(uploaded_file, reader)
                    st.session_state.processed_doc = processed_doc
                    
                    # Display processing results
                    st.success(f"✅ Document processed successfully!")
                    st.info(f"📊 Total chunks: {processed_doc['total_chunks']}")
                    
                    # Generate embeddings
                    with st.spinner("Generating embeddings..."):
                        embedded_chunks = embedder.embed_chunks(processed_doc['chunks'])
                        st.session_state.embedded_chunks = embedded_chunks
                    
                    # Build FAISS index
                    with st.spinner("Building search index..."):
                        retriever = FAISSRetriever(embedding_dim=embedder.embedding_dim)
                        retriever.build_index(embedded_chunks, index_type='flatip')
                        st.session_state.retriever = retriever
                        
                        # Create hybrid retriever (semantic + keyword)
                        hybrid_retriever = HybridRetriever(retriever, embedder)
                        st.session_state.hybrid_retriever = hybrid_retriever
                    
                    st.success("✅ System ready! Using HYBRID search (semantic + keywords) for better accuracy!")
                    
                except Exception as e:
                    st.error(f"❌ Error processing document: {str(e)}")
    
    with col2:
        st.header("❓ Ask Questions")
        
        if st.session_state.retriever is None:
            st.warning("⚠️ Please upload and process a document first.")
        else:
            # Question input
            question = st.text_input(
                "Enter your question",
                placeholder="e.g., What is the main contribution of this paper?",
                help="Ask a question about the uploaded paper"
            )
            
            # Ask button
            if st.button("🔍 Get Answer", type="primary", use_container_width=True):
                if not question or not question.strip():
                    st.warning("⚠️ Please enter a question.")
                else:
                    try:
                        start_time = time.time()
                        
                        # Generate question embedding
                        with st.spinner("Analyzing question..."):
                            question_embedding = st.session_state.embedder.embed_text(question)
                        
                        # Use HYBRID retrieval - GET MAXIMUM CHUNKS for thorough reading!
                        with st.spinner("Reading paper THOROUGHLY - analyzing 50+ sections..."):
                            source_chunks = st.session_state.hybrid_retriever.get_best_chunks_for_question(
                                question,
                                question_embedding,
                                top_k=50  # Get top 50 chunks for MAXIMUM coverage!
                            )
                        
                        # Debug: Show what was retrieved
                        if source_chunks:
                            top_chunk = source_chunks[0]
                            st.info(
                                f"🔍 Found {len(source_chunks)} relevant sections\n\n"
                                f"**Top Match:**\n"
                                f"- Semantic: {top_chunk['similarity_score']:.1%}\n"
                                f"- Keyword: {top_chunk.get('keyword_score', 0):.1%}\n"
                                f"- Hybrid: {top_chunk.get('hybrid_score', 0):.1%}"
                            )
                        
                        if not source_chunks:
                            st.warning("⚠️ No relevant content found. The answer might not be in this paper. Try rephrasing your question.")
                        else:
                            # PRIMARY: Use GENERATIVE AI with EXPLANATION focus
                            if st.session_state.generative_qa:
                                with st.spinner("🤖 Reading 20 SECTIONS and EXPLAINING results clearly..."):
                                    result = st.session_state.generative_qa.generate_from_chunks(
                                        question,
                                        source_chunks,
                                        top_k=20,  # Use top 20 chunks for maximum coverage!
                                        max_length=450
                                    )
                                    result['answer_type'] = 'Explained from paper'
                            else:
                                # FALLBACK: Use extractive QA if generative not available
                                with st.spinner("Extracting answer from paper..."):
                                    result = st.session_state.smart_qa.answer_comprehensive(
                                        question,
                                        source_chunks,
                                        max_answers=20
                                    )
                                    result['answer_type'] = 'Extracted'
                            
                            # Format the answer for better readability
                            if result.get('answer'):
                                result['answer'] = st.session_state.smart_qa.format_answer(
                                    result['answer'], 
                                    question
                                )
                            
                            processing_time = time.time() - start_time
                            
                            # Display results
                            st.markdown("---")
                            
                            # Check if answer is valid
                            if result.get('is_valid') and result.get('answer') and len(result.get('answer', '').strip()) > 2:
                                # Check answer type
                                is_generated = result.get('is_generated', False)
                                answer_type = result.get('answer_type', 'Unknown')
                                
                                # Answer section
                                confidence_class = get_confidence_class(result.get('confidence', 0))
                                
                                # Show answer type badge with overlap info
                                if is_generated:
                                    overlap_ratio = result.get('overlap_ratio', 0)
                                    if overlap_ratio >= 0.5:
                                        st.success(f"🔥 **Grounded Answer** - {overlap_ratio:.0%} from paper text (GOOD!)")
                                    elif overlap_ratio >= 0.3:
                                        st.warning(f"⚠️ **AI Answer** - {overlap_ratio:.0%} from paper text (Moderate grounding)")
                                    else:
                                        st.error(f"❌ **Low Grounding** - {overlap_ratio:.0%} from paper text")
                                else:
                                    st.info("📄 **Extracted Answer** - Direct text from paper")
                                
                                st.markdown('<div class="answer-box">', unsafe_allow_html=True)
                                st.markdown("### 💡 Answer")
                                st.markdown(f"**{result['answer']}**")
                                st.markdown('</div>', unsafe_allow_html=True)
                                
                                # Confidence and quality metrics
                                col_conf, col_consist = st.columns(2)
                                with col_conf:
                                    st.markdown(
                                        f"**Confidence:** <span class='{confidence_class}'>"
                                        f"{result['confidence']:.2%}</span>",
                                        unsafe_allow_html=True
                                    )
                                with col_consist:
                                    if 'consistency_score' in result:
                                        consistency = result['consistency_score']
                                        if consistency >= 0.7:
                                            emoji = "✅✅"
                                            quality = "Excellent"
                                        elif consistency >= 0.5:
                                            emoji = "✅"
                                            quality = "Good"
                                        elif consistency >= 0.3:
                                            emoji = "⚠️"
                                            quality = "Fair"
                                        else:
                                            emoji = "❌"
                                            quality = "Poor"
                                        
                                        st.markdown(
                                            f"**Consistency:** {consistency:.1%} {emoji}\n\n"
                                            f"*{quality} agreement*"
                                        )
                                
                                # Additional quality metrics
                                st.caption(
                                    f"📊 Words: {result.get('word_count', 0)} | "
                                    f"Analyzed: {result.get('num_chunks_analyzed', 0)} sections | "
                                    f"Found: {result.get('num_answers_found', 0)} candidates"
                                )
                                
                                # Processing time
                                st.caption(f"⏱️ Processing time: {processing_time:.2f}s")
                                
                                # Source context
                                with st.expander("📄 View Source Context", expanded=False):
                                    st.markdown('<div class="context-box">', unsafe_allow_html=True)
                                    st.markdown(result.get('source_context', result.get('answer', '')))
                                    st.markdown('</div>', unsafe_allow_html=True)
                                
                                # Retrieved chunks
                                with st.expander(f"📚 View All Retrieved Chunks ({len(source_chunks)})", expanded=False):
                                    for i, chunk in enumerate(source_chunks, 1):
                                        st.markdown(f"**Chunk {i}** (Similarity: {chunk['similarity_score']:.4f})")
                                        st.text(chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text'])
                                        st.markdown("---")
                            
                            else:
                                # No valid answer found
                                rejected_reason = result.get('rejected_for', 'unknown')
                                
                                if rejected_reason == 'inconsistency':
                                    st.error("❌ **Answer Rejected - Sections Disagree**")
                                    st.warning(
                                        f"**Consistency Score: {result.get('consistency_score', 0):.1%} ⚠️**\n\n"
                                        "The system found answers in multiple sections, but they completely contradict each other. "
                                        "This means:\n\n"
                                        "**The question likely doesn't have a clear answer in this paper.**\n\n"
                                        "Try:\n"
                                        "- Rephrasing your question more specifically\n"
                                        "- Asking about a different aspect\n"
                                        "- Checking if the paper actually discusses this topic"
                                    )
                                elif rejected_reason == 'question_mismatch':
                                    st.error("❌ **Answer Doesn't Match Question Type**")
                                    st.warning(
                                        "The system found text, but it doesn't properly answer your question.\n\n"
                                        "**Try rephrasing:**\n"
                                        "- Be more specific about what you want to know\n"
                                        "- Use different keywords\n"
                                        "- Break complex questions into simpler parts"
                                    )
                                elif rejected_reason == 'low_final_confidence':
                                    st.error("❌ **Confidence Too Low After Validation**")
                                    st.warning(
                                        f"Final confidence: {result.get('confidence', 0):.1%}\n"
                                        f"Consistency: {result.get('consistency_score', 0):.1%}\n\n"
                                        "The answer failed quality checks. The information may not be clearly stated in the paper."
                                    )
                                else:
                                    st.error("❌ No reliable answer found.")
                                    st.info(
                                        f"**Reason:** {result.get('reason', 'Unknown')}\n\n"
                                        "The system analyzed the paper but couldn't find a confident answer.\n\n"
                                        "Try:\n"
                                        "- Rephrasing your question\n"
                                        "- Being more specific\n"
                                        "- Asking about content that's actually in the paper"
                                    )
                                
                                # Still show retrieved context
                                with st.expander("📄 View Retrieved Context Anyway"):
                                    for i, chunk in enumerate(source_chunks, 1):
                                        st.markdown(f"**Chunk {i}** (Similarity: {chunk['similarity_score']:.4f})")
                                        st.text(chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text'])
                                        st.markdown("---")
                    
                    except Exception as e:
                        st.error(f"❌ Error processing question: {str(e)}")
    
    # Document preview section
    if st.session_state.processed_doc is not None:
        st.markdown("---")
        st.header("📖 Document Preview")
        
        with st.expander("View Full Processed Text", expanded=False):
            st.text_area(
                "Processed Text",
                value=st.session_state.processed_doc['full_text'][:5000] + 
                      ("\n\n... (truncated)" if len(st.session_state.processed_doc['full_text']) > 5000 else ""),
                height=300,
                disabled=True
            )
        
        # Document statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Chunks", st.session_state.processed_doc['total_chunks'])
        with col2:
            avg_chunk_len = sum(c['length'] for c in st.session_state.processed_doc['chunks']) / len(st.session_state.processed_doc['chunks'])
            st.metric("Avg Chunk Length", f"{avg_chunk_len:.0f}")
        with col3:
            total_words = sum(c['word_count'] for c in st.session_state.processed_doc['chunks'])
            st.metric("Total Words", f"{total_words:,}")
        with col4:
            st.metric("File Type", st.session_state.processed_doc['file_type'].upper())


if __name__ == "__main__":
    main()


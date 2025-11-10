"""
Test Script for Research Paper QA System
Run this to verify all components are working correctly
"""

import sys
from pathlib import Path


def test_imports():
    """Test if all required modules can be imported."""
    print("=" * 60)
    print("Testing Module Imports...")
    print("=" * 60)
    
    modules = [
        ('torch', 'PyTorch'),
        ('transformers', 'HuggingFace Transformers'),
        ('sentence_transformers', 'Sentence Transformers'),
        ('faiss', 'FAISS'),
        ('fitz', 'PyMuPDF'),
        ('docx2txt', 'docx2txt'),
        ('streamlit', 'Streamlit'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'scikit-learn'),
    ]
    
    failed = []
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            print(f"✅ {display_name} - OK")
        except ImportError as e:
            print(f"❌ {display_name} - FAILED: {e}")
            failed.append(display_name)
    
    if failed:
        print(f"\n⚠️ Failed to import: {', '.join(failed)}")
        print("Please install missing dependencies: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All imports successful!")
        return True


def test_custom_modules():
    """Test custom project modules."""
    print("\n" + "=" * 60)
    print("Testing Custom Modules...")
    print("=" * 60)
    
    try:
        from paper_reader import PaperReader
        print("✅ paper_reader.py - OK")
        
        from embedder import DocumentEmbedder
        print("✅ embedder.py - OK")
        
        from retriever import FAISSRetriever
        print("✅ retriever.py - OK")
        
        from qa_model import QAModel
        print("✅ qa_model.py - OK")
        
        from config import Config
        print("✅ config.py - OK")
        
        from utils import format_confidence
        print("✅ utils.py - OK")
        
        print("\n✅ All custom modules loaded successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error loading custom modules: {e}")
        return False


def test_paper_reader():
    """Test the PaperReader module."""
    print("\n" + "=" * 60)
    print("Testing PaperReader...")
    print("=" * 60)
    
    try:
        from paper_reader import PaperReader
        
        reader = PaperReader(chunk_size=512, chunk_overlap=50)
        print(f"✅ PaperReader initialized (chunk_size={reader.chunk_size})")
        
        # Test text cleaning
        test_text = "This is a    test\n\n\nwith multiple   spaces."
        cleaned = reader.clean_text(test_text)
        print(f"✅ Text cleaning works")
        
        # Test chunking
        chunks = reader.chunk_text("This is a sample text. " * 100)
        print(f"✅ Text chunking works ({len(chunks)} chunks created)")
        
        print("\n✅ PaperReader test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ PaperReader test failed: {e}")
        return False


def test_embedder():
    """Test the DocumentEmbedder module."""
    print("\n" + "=" * 60)
    print("Testing DocumentEmbedder...")
    print("=" * 60)
    
    try:
        from embedder import DocumentEmbedder
        
        print("Loading embedding model (this may take a minute)...")
        embedder = DocumentEmbedder(model_name='mpnet')  # Use faster model for testing
        print(f"✅ Model loaded: {embedder.model_name} (dim={embedder.embedding_dim})")
        
        # Test single embedding
        text = "Deep learning has revolutionized natural language processing."
        embedding = embedder.embed_text(text)
        print(f"✅ Single text embedding works (shape: {embedding.shape})")
        
        # Test batch embedding
        texts = ["First text.", "Second text.", "Third text."]
        embeddings = embedder.embed_batch(texts, show_progress=False)
        print(f"✅ Batch embedding works (shape: {embeddings.shape})")
        
        # Test similarity
        sim = embedder.compute_similarity(embeddings[0], embeddings[1])
        print(f"✅ Similarity computation works (score: {sim:.4f})")
        
        print("\n✅ DocumentEmbedder test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ DocumentEmbedder test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retriever():
    """Test the FAISSRetriever module."""
    print("\n" + "=" * 60)
    print("Testing FAISSRetriever...")
    print("=" * 60)
    
    try:
        from embedder import DocumentEmbedder
        from retriever import FAISSRetriever
        
        # Create sample chunks with embeddings
        embedder = DocumentEmbedder(model_name='mpnet')
        
        chunks = [
            {'chunk_id': 0, 'text': 'Deep learning uses neural networks.'},
            {'chunk_id': 1, 'text': 'Natural language processing is important.'},
            {'chunk_id': 2, 'text': 'Transformers are powerful models.'}
        ]
        
        embedded_chunks = embedder.embed_chunks(chunks)
        print(f"✅ Created {len(embedded_chunks)} embedded chunks")
        
        # Build index
        retriever = FAISSRetriever(embedding_dim=embedder.embedding_dim)
        retriever.build_index(embedded_chunks, index_type='flatip')
        print(f"✅ FAISS index built (total vectors: {retriever.index.ntotal})")
        
        # Test retrieval
        query = "What are transformers?"
        query_emb = embedder.embed_text(query)
        results = retriever.retrieve(query_emb, top_k=2)
        print(f"✅ Retrieval works (found {len(results)} results)")
        
        if results:
            print(f"   Top result: '{results[0]['text'][:50]}...' (score: {results[0]['similarity_score']:.4f})")
        
        print("\n✅ FAISSRetriever test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ FAISSRetriever test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_qa_model():
    """Test the QAModel module."""
    print("\n" + "=" * 60)
    print("Testing QAModel...")
    print("=" * 60)
    
    try:
        from qa_model import QAModel
        
        print("Loading QA model (this may take a minute)...")
        qa = QAModel(model_name='distilbert')  # Use faster model for testing
        print(f"✅ Model loaded: {qa.model_name}")
        
        # Test question answering
        context = """
        Deep learning is a subset of machine learning that uses neural networks
        with multiple layers. These neural networks can learn complex patterns
        from large amounts of data.
        """
        
        question = "What is deep learning?"
        result = qa.answer_question(question, context)
        
        print(f"✅ QA works")
        print(f"   Question: {question}")
        if result['is_valid']:
            print(f"   Answer: {result['answer']}")
            print(f"   Confidence: {result['confidence']:.4f}")
        else:
            print(f"   No valid answer (confidence too low)")
        
        print("\n✅ QAModel test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ QAModel test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gpu_availability():
    """Test if GPU is available."""
    print("\n" + "=" * 60)
    print("Testing GPU Availability...")
    print("=" * 60)
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   Number of GPUs: {torch.cuda.device_count()}")
            return True
        else:
            print("⚠️ CUDA not available - will use CPU")
            print("   (This is fine but processing will be slower)")
            return True
            
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("RESEARCH PAPER QA SYSTEM - SYSTEM TEST")
    print("=" * 70)
    
    results = []
    
    # Run tests
    results.append(("Import Test", test_imports()))
    
    if results[-1][1]:  # Only continue if imports succeeded
        results.append(("Custom Modules Test", test_custom_modules()))
        results.append(("GPU Availability", test_gpu_availability()))
        results.append(("PaperReader Test", test_paper_reader()))
        results.append(("DocumentEmbedder Test", test_embedder()))
        results.append(("FAISSRetriever Test", test_retriever()))
        results.append(("QAModel Test", test_qa_model()))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:.<40} {status}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, passed in results if passed)
    
    print("\n" + "=" * 70)
    print(f"Total: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nTo start the application, run:")
        print("  streamlit run app.py")
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
        print("Make sure all dependencies are installed:")
        print("  pip install -r requirements.txt")
    
    print("=" * 70)
    
    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)



from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pytest

from agentic_rag.agent.tools.list_files import list_files
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.ingestion.chunker import TextChunker

@pytest.mark.asyncio
async def test_large_file_ingestion_performance():
    """Test performance of loading and chunking a large file."""
    with tempfile.NamedTemporaryFile(suffix=".txt") as tmp:
        file_path = Path(tmp.name)
        # Create a ~5MB file
        large_content = "This is a test line. " * 250000 
        file_path.write_text(large_content)
        
        start_time = time.time()
        docs = await DocumentLoader.load_text(file_path)
        load_time = time.time() - start_time
        
        assert len(docs) == 1
        assert len(docs[0].content) > 1_000_000
        
        chunker = TextChunker(chunk_size=1000, overlap=100)
        start_time = time.time()
        chunks = chunker.chunk_documents(docs)
        chunk_time = time.time() - start_time
        
        print(f"\nLoad time: {load_time:.2f}s, Chunk time: {chunk_time:.2f}s for {len(chunks)} chunks")
        assert len(chunks) > 1000
        assert chunk_time < 10.0 # Should be reasonably fast

@pytest.mark.asyncio
async def test_large_directory_listing_performance():
    """Test performance of listing a large number of files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        dir_path = Path(tmp_dir)
        # Create 500 dummy files
        for i in range(500):
            (dir_path / f"file_{i}.txt").write_text("test")
            
        from agentic_rag.config import settings
        original_path = settings.file_search_path
        settings.file_search_path = str(dir_path)
        
        try:
            start_time = time.time()
            result = await list_files("")
            list_time = time.time() - start_time
            
            assert "file_0.txt" in result
            assert "file_499.txt" in result
            assert list_time < 1.0
        finally:
            settings.file_search_path = original_path

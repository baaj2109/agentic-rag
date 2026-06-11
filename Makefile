.PHONY: install sync lint test test-fast clean run-api run-ui run-cli index reset

install:
	uv sync

sync:
	uv sync

lint:
	uv run ruff check src/ tests/

test:
	uv run pytest tests/ -v --tb=short

test-fast:
	uv run pytest tests/ -x --tb=short -q

clear-db:
	rm -rf chroma_db/

clean:
	rm -rf chroma_db/ .pytest_cache uv.lock
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

run-api:
	uv run agentic-rag serve

run-ui:
	uv run streamlit run src/agentic_rag/ui.py

run-cli:
	@echo "Usage: make run-cli ARGS=\"query 'your question'\""
	uv run agentic-rag $(ARGS)

index:
	@echo "Usage: make index ARGS=\"./my_docs\""
	uv run agentic-rag index $(ARGS)

reset:
	uv run agentic-rag reset

stats:
	uv run agentic-rag stats

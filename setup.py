from pathlib import Path

directories = [
    "app/core",
    "app/services",
    "app/routes",
    "app/schemas",
    "data/uploads",
    "chroma_db"
]

files = [
    "app/__init__.py",
    "app/core/__init__.py",
    "app/core/embeddings.py",
    "app/core/vector_store.py",
    "app/services/__init__.py",
    "app/services/parser.py",
    "app/services/chunker.py",
    "app/services/ingestion.py",
    "app/services/retrieval.py",
    "app/services/generation.py",
    "app/routes/__init__.py",
    "app/routes/documents.py",
    "app/routes/query.py",
    "app/schemas/__init__.py",
    "app/schemas/query.py",
]

# Create directories
for directory in directories:
    Path(directory).mkdir(parents=True, exist_ok=True)

# Create empty files without overwriting existing ones
for file in files:
    Path(file).touch(exist_ok=True)

print("Project structure created successfully!")
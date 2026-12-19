"""
Enterprise AI Support Copilot
Project Structure Validator

Run from the project root:
    python template.py

This script documents and validates the current project structure.
It does NOT create, delete, or overwrite project files or folders.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Directories used by the current project.
EXPECTED_DIRECTORIES = [
    "config",
    "data",
    "data/knowledge_base",
    "logs",
    "notebooks",
    "scripts",
    "src",
    "src/database",
    "src/graph",
    "src/prompts",
    "src/rag",
    "src/tools",
    "tests",
    "tests/database",
    "tests/graph",
    "tests/rag",
    "tests/tools",
]

# Main source and configuration files visible in the current project.
EXPECTED_FILES = [
    # Project root
    "app.py",
    "README.md",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    # Configuration
    "config/config.json",
    "config/settings.py",
    # Knowledge-base ingestion
    "scripts/__init__.py",
    "scripts/ingest_knowledge_base.py",
    # Source package
    "src/__init__.py",
    # Database
    "src/database/__init__.py",
    "src/database/connection.py",
    "src/database/models.py",
    "src/database/ticket_repository.py",
    # LangGraph workflow
    "src/graph/__init__.py",
    "src/graph/state.py",
    "src/graph/nodes.py",
    "src/graph/edges.py",
    "src/graph/workflow.py",
    # Prompt
    "src/prompts/system_prompt.py",
    # RAG pipeline
    "src/rag/__init__.py",
    "src/rag/embeddings.py",
    "src/rag/generator.py",
    "src/rag/ingestion.py",
    "src/rag/retriever.py",
    "src/rag/splitter.py",
    "src/rag/vector_store.py",
    # Agent tools
    "src/tools/__init__.py",
    "src/tools/knowledge_search.py",
    "src/tools/ticket_creation.py",
    "src/tools/ticket_lookup.py",
    # Test package
    "tests/__init__.py",
]

# Created/used by the application at runtime.
RUNTIME_DIRECTORIES = [
    "chroma_db",
]


def check_paths(paths, path_type):
    """Check paths without creating, deleting, or modifying anything."""
    existing = []
    missing = []

    for relative_path in paths:
        full_path = PROJECT_ROOT / relative_path
        present = (
            full_path.is_dir() if path_type == "directory" else full_path.is_file()
        )

        (existing if present else missing).append(relative_path)

    return existing, missing


def print_section(title, existing, missing):
    print(f"\n{title}")
    print("-" * len(title))

    for item in existing:
        print(f"[OK]      {item}")

    for item in missing:
        print(f"[MISSING] {item}")


def main():
    print("\n" + "=" * 65)
    print("       ENTERPRISE AI SUPPORT COPILOT")
    print("             PROJECT STRUCTURE CHECK")
    print("=" * 65)
    print(f"\nProject root: {PROJECT_ROOT}")
    print("Read-only check: this script will not create or change anything.")

    existing_dirs, missing_dirs = check_paths(EXPECTED_DIRECTORIES, "directory")
    existing_files, missing_files = check_paths(EXPECTED_FILES, "file")
    existing_runtime, missing_runtime = check_paths(RUNTIME_DIRECTORIES, "directory")

    print_section("PROJECT DIRECTORIES", existing_dirs, missing_dirs)
    print_section("MAIN PROJECT FILES", existing_files, missing_files)
    print_section("RUNTIME DIRECTORIES", existing_runtime, missing_runtime)

    total_missing = len(missing_dirs) + len(missing_files) + len(missing_runtime)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("-" * 65)
    print(f"Directories found: {len(existing_dirs)}/{len(EXPECTED_DIRECTORIES)}")
    print(f"Files found:       {len(existing_files)}/{len(EXPECTED_FILES)}")
    print(f"Runtime folders:   {len(existing_runtime)}/{len(RUNTIME_DIRECTORIES)}")

    if total_missing == 0:
        print("\nProject structure check completed successfully.")
    else:
        print(f"\nCheck completed with {total_missing} missing item(s).")
        print("Review [MISSING] entries; do not create them blindly.")

    print("=" * 65)


if __name__ == "__main__":
    main()

"""Fail fast, with the fix in the message, before any work starts."""

import importlib.util
import os
import sys

from src.config import DATA_DIR, OUTPUT_DIR, ROOT

REQUIRED_PACKAGES = (
    "pdfplumber", "pypdf", "pymupdf", "openai", "instructor", "httpx", "dotenv", "logfire",
    "nltk", "spacy", "en_core_web_md", "tiktoken", "numpy", "faiss", "rank_bm25",
    "rich", "pandas", "matplotlib", "seaborn",
)


def _fail(*lines):
    print(*lines, sep="\n", file=sys.stderr)
    raise SystemExit(1)


def ensure_dependencies(packages=REQUIRED_PACKAGES):
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        _fail(
            f"Missing required packages: {', '.join(missing)}",
            "Activate the virtual environment and install them:",
            "  source .venv/bin/activate",
            "  python -m pip install -r requirements.txt",
        )


def ensure_nltk_data():
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        _fail(
            "Missing NLTK sentence tokenizer data. Install it with:",
            "  python -m nltk.downloader -d .venv/nltk_data punkt_tab",
        )


def find_pdf(data_dir=DATA_DIR):
    """Return the first PDF in data_dir, in alphabetical order (ignoring case)."""
    pdfs = [
        path for path in data_dir.glob("*")
        if path.is_file() and path.suffix.lower() == ".pdf" and not path.name.startswith(".")
    ]
    if not pdfs:
        _fail(f"No PDF found in {data_dir}", "Add a PDF file to that folder.")
    return min(pdfs, key=lambda path: (path.name.lower(), path.name))


def ensure_api_key(env_path=ROOT / ".env"):
    from dotenv import load_dotenv

    load_dotenv(env_path)
    if not os.getenv("OPENROUTER_API_KEY", "").strip():
        _fail(
            "Missing OPENROUTER_API_KEY. Create a .env file from the example and add your key:",
            "  cp .env.example .env",
        )


def run_startup_checks(needs_api_key):
    ensure_dependencies()
    ensure_nltk_data()
    find_pdf()
    if needs_api_key:
        ensure_api_key()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

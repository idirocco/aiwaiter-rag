"""Does size, overlap or a clean boundary keep facts whole? Run: python -m scripts.chunk_size_check"""

from statistics import mean

from src.chunk_report import facts_kept_whole
from src.chunkers import chunk_document
from src.config import PAGE_RANGE, PARSER
from src.parser_facts import load_facts
from src.parsers import parse
from src.schemas import ChunkingConfig
from src.startup_checks import find_pdf

SETTINGS = [
    ("fixed_size", 256, 0), ("fixed_size", 256, 50), ("fixed_size", 256, 100),
    ("fixed_size", 512, 0), ("fixed_size", 512, 100), ("fixed_size", 668, 0),
    ("sentence", 2, 0), ("sentence", 3, 0), ("sentence", 5, 0), ("sentence", 5, 1),
]


def main():
    path = find_pdf()
    facts = load_facts(path.name, PAGE_RANGE)
    if not facts:
        raise SystemExit("data/parser_facts.json has no facts for these pages of this PDF.")
    document = parse(path)
    print("| Chunker | Size | Overlap | Chunks | Avg length | Facts whole |\n|---|---:|---:|---:|---:|---:|")
    for chunker, size, overlap in SETTINGS:
        settings = ChunkingConfig(parser=PARSER, chunker=chunker, chunk_size=size, overlap=overlap)
        chunks = chunk_document(document, settings)
        average = mean(len(chunk.text) for chunk in chunks)
        whole = facts_kept_whole(document, chunks, facts)
        print(f"| {chunker} | {size} | {overlap} | {len(chunks)} | {average:.0f} | {whole}/{len(facts)} |")


if __name__ == "__main__":
    main()

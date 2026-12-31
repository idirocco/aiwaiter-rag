"""The `qa` step: generate the questions for every config, save them and print a summary."""

import json
from collections import Counter
from dataclasses import asdict
from statistics import mean

from rich.console import Console
from rich.table import Table

from src import config
from src.chunkers import chunk_document, count_tokens
from src.embeddings import embed_texts
from src.llm import StructuredLLM
from src.parsers import parse
from src.qa_generation import Corpus, generate, judge_prompt, keep_common_slots, similar_chunks, writer_prompt
from src.schemas import QADraft

SAMPLES = 5
MIN_QUESTIONS = 20  # required by the spec
SIMILARITY_MODEL = "text-embedding-3-large"
# Assumptions for the estimate: replies with reasoning, and tries needed per accepted question.
REPLY_TOKENS = {config.QA_MODEL: 900, config.JUDGE_MODEL: 400}
TRIES = 2


def build_corpora(pdf_path):
    document = parse(pdf_path)
    corpora = {}
    for name, chunking in config.CHUNKING_CONFIGS.items():
        chunks = chunk_document(document, chunking)
        vectors, _ = embed_texts([chunk.text for chunk in chunks], SIMILARITY_MODEL)
        corpora[name] = Corpus(chunks, document.text, similar_chunks(chunks, vectors))
    return corpora


def estimate_cost(corpora):
    """Return a rough cost in dollars, ignoring any cached replies."""
    total = 0.0
    draft = QADraft(question="x " * 20, answer="x " * 25, evidence="x", question_type="factual")
    for corpus in corpora.values():
        prompts = {config.QA_MODEL: [], config.JUDGE_MODEL: []}
        for index, chunk in enumerate(corpus.chunks):
            others = [corpus.chunks[at] for at in corpus.similar[index]]
            prompts[config.QA_MODEL].append(count_tokens(writer_prompt(chunk, "factual")))
            prompts[config.JUDGE_MODEL].append(count_tokens(judge_prompt(draft, chunk, others)))
        for model, sizes in prompts.items():
            price_in, price_out = config.LLM_PRICES[model]
            total += config.QA_PER_CONFIG * TRIES * (mean(sizes) * price_in + REPLY_TOKENS[model] * price_out) / 1e6
    return total


def _save(folder, by_config, rejections):
    folder.mkdir(parents=True, exist_ok=True)
    for name, questions in by_config.items():
        (folder / f"{name}.jsonl").write_text("".join(f"{q.model_dump_json()}\n" for q in questions), encoding="utf-8")
    (folder / "rejected.json").write_text(json.dumps(
        {name: [asdict(rejection) for rejection in rejected] for name, rejected in rejections.items()},
        indent=2, ensure_ascii=False,
    ), encoding="utf-8")


def generate_and_report(pdf_path, console=None, llm=None):
    console = console or Console()
    corpora = build_corpora(pdf_path)
    estimate = estimate_cost(corpora)
    console.print(f"Rough estimate without cached replies: ${estimate:.2f}. Spending limit: ${config.MAX_QA_COST:.2f}.")
    if estimate > config.MAX_QA_COST:
        raise ValueError("the estimate is over MAX_QA_COST in src/config.py.")

    llm = llm or StructuredLLM(config.MAX_QA_COST)
    filled, rejections = {}, {}
    try:
        for name, corpus in corpora.items():
            filled[name], rejections[name] = generate(corpus, llm, config.QA_PER_CONFIG)
            console.print(f"{name}: {len(filled[name])}/{config.QA_PER_CONFIG} questions, {len(rejections[name])} drafts rejected")
    finally:
        console.print(f"API calls: {llm.api_calls}, from cache: {llm.cached_calls}, cost: ${llm.cost:.3f}")
        llm.close()
    by_config = keep_common_slots(filled)
    _save(config.OUTPUT_DIR / "qa", by_config, rejections)

    table = Table(title="Synthetic questions")
    for column in ("Config", "Usable chunks", "Questions", "Valid chunk IDs", "Avg length", "Types", "Drafts rejected"):
        table.add_column(column)
    for name, questions in by_config.items():
        corpus = corpora[name]
        ids = {chunk.id for chunk in corpus.chunks}
        types = Counter(question.metadata.question_type for question in questions)
        table.add_row(
            name, f"{sum(map(corpus.usable, range(len(corpus.chunks))))}/{len(corpus.chunks)}", str(len(questions)),
            f"{sum(q.relevant_chunk_ids[0] in ids for q in questions)}/{len(questions)}",
            f"{mean(len(q.question.split()) for q in questions):.0f} words" if questions else "n/a",
            ", ".join(f"{count} {kind}" for kind, count in types.most_common()), str(len(rejections[name])),
        )
    console.print(table)
    kept = len(next(iter(by_config.values())))
    if kept < config.QA_PER_CONFIG:
        console.print(f"Kept the {kept} positions that every config filled, out of {config.QA_PER_CONFIG}.")
    if kept < MIN_QUESTIONS:
        console.print(f"Warning: the spec needs at least {MIN_QUESTIONS} questions per config.", style="bold red")
    for name, questions in by_config.items():
        console.print(f"\n{name}: {SAMPLES} questions to check", style="bold")
        for question in questions[::max(len(questions) // SAMPLES, 1)][:SAMPLES]:
            console.print(f"  p{question.metadata.source_page} Q: {question.question}", markup=False)
            console.print(f"      A: {question.answer}", markup=False)
    console.print(f"\nAll questions and rejected drafts: {config.OUTPUT_DIR / 'qa'}")

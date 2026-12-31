"""Write synthetic questions for each chunking config, each with exactly one right chunk.

A question passes code checks first, then a judge from a different model family. Nothing here runs a
question through the retrievers, so retrieval results cannot influence which questions are kept.
"""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from src import config
from src.llm import InvalidReply, StructuredLLM
from src.schemas import Chunk, QADraft, QAExample, QAMetadata, QAVerdict

SHINGLE = 6  # words in a row that count as copied or repeated text
MIN_EVIDENCE_WORDS = 3
MIN_CHUNK_CHARS = 80
MAX_REPEATED_SHARE = 0.5
MENTIONS_SOURCE = re.compile(
    r"\b(according to|passage|excerpt|textbook|chapter|the (text|book|document|table|figure|list|section)|table \d|figure \d"
    r"|the guidance|mentioned|listed|described|highlighted)\b", re.IGNORECASE)
MESSY_ANSWER = re.compile(r"\b(the passage|question:|answer:|evidence:)", re.IGNORECASE)


def words(text):
    return re.findall(r"\w+", text.lower())


def _joined(text):
    return f" {' '.join(words(text))} "


def _shingles(text):
    found = words(text)
    return [tuple(found[at:at + SHINGLE]) for at in range(len(found) - SHINGLE + 1)]


@dataclass
class Rejection:
    slot: int
    chunk_id: str
    reason: str
    question: str = ""


@dataclass
class Corpus:
    """One config's chunks, with what is needed to spot text that appears in more than one place."""

    chunks: list[Chunk]
    text: str
    similar: list[list[int]]  # for each chunk, the other chunks the judge compares it with
    _joined_chunks: list[str] = field(init=False)
    _joined_text: str = field(init=False)
    _repeated: set = field(init=False)

    def __post_init__(self):
        self._joined_chunks = [_joined(chunk.text) for chunk in self.chunks]
        self._joined_text = _joined(self.text)
        self._repeated = {shingle for shingle, count in Counter(_shingles(self.text)).items() if count > 1}

    def usable(self, index):
        """Whether a chunk has enough text of its own, not printed elsewhere in the document."""
        text = self.chunks[index].text
        shingles = _shingles(text)
        if len(text) < MIN_CHUNK_CHARS or not shingles:
            return False
        return sum(shingle in self._repeated for shingle in shingles) / len(shingles) <= MAX_REPEATED_SHARE

    def problem(self, index, draft):
        """Return what is wrong with a draft, in words the writer can act on, or None."""
        evidence = _joined(draft.evidence)
        if len(evidence.split()) < MIN_EVIDENCE_WORDS:
            return "The evidence is too short to show what the fact is about."
        if evidence not in self._joined_chunks[index]:
            return "The evidence is not an exact quote from the passage."
        if self._joined_text.count(evidence.rstrip()) > 1 or any(
            evidence in other for at, other in enumerate(self._joined_chunks) if at != index
        ):
            return "The evidence also appears in another passage. Ask about something only this passage says."
        if MENTIONS_SOURCE.search(draft.question):
            return "The question refers to its source, with words such as passage, table, listed or mentioned."
        if MESSY_ANSWER.search(draft.answer):
            return "The answer must contain only the answer itself."
        if set(_shingles(draft.question)) & set(_shingles(self.chunks[index].text)):
            return f"The question copies {SHINGLE} or more words in a row from the passage. Use different wording."
        return None


def _top(similarity, count):
    """Return the most similar other chunks for each row of a square matrix."""
    similarity = similarity.copy()
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, :count]


def _word_similarity(texts):
    """Return the cosine similarity of chunks by shared words, giving rare words more weight."""
    counts = [set(words(text)) for text in texts]
    frequency = Counter(word for found in counts for word in found)
    column = {word: at for at, word in enumerate(frequency)}
    matrix = np.zeros((len(texts), max(len(column), 1)))
    for row, found in enumerate(counts):
        for word in found:
            matrix[row, column[word]] = np.log(len(texts) / frequency[word]) + 1e-6
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
    return matrix @ matrix.T


def similar_chunks(chunks, vectors, count=2):
    """Pick each chunk's neighbors, plus the closest chunks by meaning and by words.

    Using both kinds of similarity avoids favoring vector or keyword search in the final questions.
    """
    by_meaning, by_words = _top(vectors @ vectors.T, count), _top(_word_similarity([c.text for c in chunks]), count)
    picked = []
    for index in range(len(chunks)):
        neighbors = [at for at in (index - 1, index + 1) if 0 <= at < len(chunks)]
        picked.append(list(dict.fromkeys([*neighbors, *by_meaning[index].tolist(), *by_words[index].tolist()]) ))
        picked[-1] = [at for at in picked[-1] if at != index]
    return picked


def _fill(template, values):
    # One pass, so text inserted from the PDF is never treated as a placeholder.
    return re.sub(r"\[([A-Z_]+)\]", lambda match: values[match[1]], template)


def writer_prompt(chunk, question_type, feedback=()):
    notes = "".join(f'\nRejected: "{question}"\nProblem: {reason}\n' for question, reason in feedback)
    if notes:
        notes = f"\nYour earlier attempts were rejected. Write a different question that avoids these problems.\n{notes}"
    template = (config.PROMPTS_DIR / "qa_generation.txt").read_text(encoding="utf-8")
    return _fill(template, {"QUESTION_TYPE": question_type, "PASSAGE": chunk.text, "FEEDBACK": notes})


def judge_prompt(draft, chunk, others):
    listed = "\n".join(f'<passage number="{n}">\n{other.text}\n</passage>' for n, other in enumerate(others, 1))
    template = (config.PROMPTS_DIR / "qa_judge.txt").read_text(encoding="utf-8")
    return _fill(template, {
        "QUESTION": draft.question, "ANSWER": draft.answer, "PASSAGE": chunk.text, "OTHERS": listed or "none",
    })


def _verdict_problem(verdict, other_count):
    failed = [name for name in ("answerable", "answer_correct", "specific", "natural") if not getattr(verdict, name)]
    if any(1 <= number <= other_count for number in verdict.other_passages):
        failed.append("answered elsewhere")
    return f"Judge ({', '.join(failed)}): {verdict.reason}" if failed else None


def write_question(corpus: Corpus, index: int, slot: int, llm: StructuredLLM):
    """Return (question or None, rejections) for one chunk."""
    chunk = corpus.chunks[index]
    others = [corpus.chunks[at] for at in corpus.similar[index]]
    question_type = config.QA_TYPE_CYCLE[slot % len(config.QA_TYPE_CYCLE)]
    feedback, rejections = [], []
    for _ in range(config.QA_ATTEMPTS):
        try:
            draft = llm.ask(config.QA_MODEL, writer_prompt(chunk, question_type, feedback), QADraft, config.QA_EFFORT)
            problem = corpus.problem(index, draft)
            if not problem:
                verdict = llm.ask(config.JUDGE_MODEL, judge_prompt(draft, chunk, others), QAVerdict, config.JUDGE_EFFORT)
                problem = _verdict_problem(verdict, len(others))
        except InvalidReply as error:
            # The same prompt would probably fail again, so move on to another chunk.
            rejections.append(Rejection(slot, chunk.id, f"Invalid reply: {error}"))
            break
        if not problem:
            return QAExample(
                question=draft.question, answer=draft.answer, relevant_chunk_ids=[chunk.id],
                metadata=QAMetadata(
                    source_page=chunk.page_number, chunk_method=chunk.method, question_type=draft.question_type,
                    generation_method=config.QA_MODEL, evidence=draft.evidence, slot=slot,
                ),
            ), rejections
        rejections.append(Rejection(slot, chunk.id, problem, draft.question))
        feedback.append((draft.question, problem))
    return None, rejections


def _nearest(corpus, slot, slots, taken):
    """Return the closest free chunk to a slot's position in the document."""
    target = (slot + 0.5) / slots * len(corpus.text)
    free = [at for at in range(len(corpus.chunks)) if at not in taken and corpus.usable(at)]
    return min(
        free, default=None,
        key=lambda at: abs((corpus.chunks[at].start_char + corpus.chunks[at].end_char) / 2 - target),
    )


def generate(corpus: Corpus, llm: StructuredLLM, slots: int = config.QA_PER_CONFIG):
    """Fill evenly spaced slots with one question each. Returns (questions by slot, rejections)."""
    questions, rejections, taken = {}, [], set()
    for _ in range(config.QA_CHUNKS_PER_SLOT):
        # Chunks are assigned in order before any call, so results do not depend on thread timing.
        jobs = []
        for slot in range(slots):
            if slot not in questions and (index := _nearest(corpus, slot, slots, taken)) is not None:
                taken.add(index)
                jobs.append((slot, index))
        with ThreadPoolExecutor(config.QA_WORKERS) as pool:
            futures = [pool.submit(write_question, corpus, index, slot, llm) for slot, index in jobs]
            try:
                results = [future.result() for future in futures]
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        for (slot, _), (question, rejected) in zip(jobs, results):
            rejections += rejected
            if question:
                questions[slot] = question
    return dict(sorted(questions.items())), rejections


def keep_common_slots(by_config):
    """Keep only the slots every config filled, so all configs have the same number of questions."""
    common = set.intersection(*(set(questions) for questions in by_config.values()))
    return {name: [questions[slot] for slot in sorted(common)] for name, questions in by_config.items()}

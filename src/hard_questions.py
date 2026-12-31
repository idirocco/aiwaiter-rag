"""The `hard` step: write a second, harder test set from the whole document.

An answer is stored as facts, each with every quote that states it, so the same questions work for
every chunking config. Nothing here runs a question through the retrievers.
"""

import json
import re
import sqlite3
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import ceil

from rich.console import Console
from rich.table import Table

from src import config
from src.chunkers import chunk_document, count_tokens
from src.llm import CACHE_PATH, InvalidReply, StructuredLLM
from src.parsers import parse
from src.qa_generation import MENTIONS_SOURCE, MESSY_ANSWER, _fill, _joined, _shingles, words
from src.schemas import DraftFact, HardDraft, HardDrafts, HardFact, HardQuestion, HardVerdict

KINDS = ("repeated", "several_chunks", "staff_wording")
QUOTE_WORDS = (3, 25)  # longer quotes may not fit inside one small chunk
SAME_PLACE_WORDS = 60  # quotes closer than this are one place, not a repeated answer
START_CHARS = 300
# For the estimate, measured in a trial: reply tokens, with reasoning.
WRITER_TOKENS_PER_QUESTION = 300
JUDGE_REPLY_TOKENS = 2800
SPARE = 1.3  # questions asked for, for each one still missing


# What each kind of question must be. The writer and the judge both read it.
KIND_RULES = {
    "repeated": (
        "The answer is one fact that the textbook states in at least two places, far apart, possibly in different words. "
        "Facts that apply everywhere, such as limits, cleaning rules or storage rules, are often repeated. It counts as one fact: list it once, with one quote."
    ),
    "several_chunks": (
        "The answer needs information from two or three different parts of the textbook, far apart. Someone who finds only one "
        "part cannot answer it. It is still one question about one topic, task or decision: the parts belong together. "
        "Two unrelated questions joined with \"and\" are not allowed, and neither is an unlikely story built to connect them."
    ),
    "staff_wording": (
        "It is worded the way real restaurant staff talk or type, not the way a textbook does: everyday words, short, one or "
        "two sentences. It avoids official terms such as hot-hold unit, potentially hazardous food, critical limit, "
        "contamination, sanitize or internal temperature."
    ),
}
# One of these is added for the writer, in turn, for variety. The style examples are about other topics on purpose.
ANGLES = {
    "repeated": ("",),
    "several_chunks": (
        "Compare the same kind of rule for two foods, tasks or stages, such as how long, how hot, or where to store.",
        "Follow one food through two stages, such as receiving and storing, or cooling and reheating.",
        "Ask about one task whose steps or limits are explained in different parts.",
    ),
    "staff_wording": (
        'Style: typed fast on a phone during a rush, lower case, little punctuation. For example: "fryer oil looks super dark, still ok to use?"',
        'Style: something just went wrong and they need to know what to do. For example: "I dropped the clean pans on the floor, do I just wipe them?"',
        'Style: a new person who does not know the official word. For example: "what\'s that sticker thing we put on the boxes when they come in?"',
        'Style: a specific case with their own numbers. For example: "we opened this milk 5 days ago, is it still fine?"',
    ),
}


class Places:
    """Find quotes in the document and in every config's chunks, ignoring punctuation and case."""

    def __init__(self, text, chunks_by_config):
        self._text = _joined(text)
        self._chunks = {name: [(chunk.id, _joined(chunk.text)) for chunk in chunks] for name, chunks in chunks_by_config.items()}

    def positions(self, quote):
        """Return the word position of every appearance of a quote in the document."""
        return [self._text[:match.start()].count(" ") for match in re.finditer(f"(?={re.escape(_joined(quote))})", self._text)]

    def right_chunks(self, facts):
        """Return, for each config, the set of chunk IDs that state each fact."""
        quotes = [[_joined(quote) for quote in fact.quotes] for fact in facts]
        return {
            name: [{chunk_id for chunk_id, text in chunks if any(quote in text for quote in group)} for group in quotes]
            for name, chunks in self._chunks.items()
        }


def _quote_problem(quote, places):
    low, high = QUOTE_WORDS
    if not low <= len(words(quote)) <= high:
        return f"Each quote must have {low} to {high} words."
    if not places.positions(quote):
        return f'This quote is not exactly in the textbook: "{quote}"'
    return None


def draft_problem(kind, draft, places, text):
    """Return what is wrong with a draft, in words the writer can act on, or None."""
    for fact in draft.facts:
        if problem := _quote_problem(fact.quote, places):
            return problem
    if MENTIONS_SOURCE.search(unicodedata.normalize("NFKC", draft.question)):
        return "The question refers to its source, with words such as table, listed or mentioned."
    if MESSY_ANSWER.search(draft.answer):
        return "The answer must contain only the answer itself."
    if set(_shingles(draft.question)) & set(_shingles(text)):
        return "The question copies 6 or more words in a row from the textbook. Use different wording."
    if kind == "several_chunks" and not 2 <= len(draft.facts) <= 3:
        return "The question must need two or three facts from different parts of the textbook."
    if kind == "repeated" and len(draft.facts) != 1:
        return "The question must need exactly one fact."
    if kind == "staff_wording" and len(draft.facts) > 2:
        return "The question needs too many facts. Ask something simpler."
    return None


def verdict_problem(verdict):
    failed = [name for name in ("natural", "fits_kind", "specific", "answer_correct", "needs_every_fact") if not getattr(verdict, name)]
    return f"Judge ({', '.join(failed)}): {verdict.reason}" if failed else None


def collect_facts(draft, verdict, places):
    """Join the writer's quote for each fact with the valid quotes the judge found elsewhere."""
    facts = []
    for number, fact in enumerate(draft.facts, 1):
        quotes, seen = [], set()
        for quote in [fact.quote, *(quote for place in verdict.places if place.fact == number for quote in place.quotes)]:
            key = _joined(quote)
            if key not in seen and _quote_problem(quote, places) is None:
                seen.add(key)
                quotes.append(" ".join(quote.split()))
        facts.append(HardFact(fact=fact.fact, quotes=quotes))
    return facts


def _separate_places(fact, places):
    """Count the places in the document that state a fact, treating nearby quotes as one."""
    count, last = 0, None
    for position in sorted(position for quote in fact.quotes for position in places.positions(quote)):
        if last is None or position - last > SAME_PLACE_WORDS:
            count += 1
            last = position
    return count


def fact_problem(kind, facts, places):
    """Check that the facts work with every chunking config."""
    for name, by_fact in places.right_chunks(facts).items():
        if not all(by_fact):
            return f"A fact is not whole in any chunk of {name}. Use shorter quotes."
        if kind == "several_chunks" and set.intersection(*by_fact):
            return "One short passage already has every fact. Combine parts that are further apart."
    if kind == "repeated" and _separate_places(facts[0], places) < 2:
        return "The textbook states this answer in one place only. Pick a fact that it repeats elsewhere."
    return None


def writer_prompt(kind, count, turn, text, accepted=(), rejected=()):
    """Ask for `count` questions, each with its own starting point and angle. `turn` shifts them between calls."""
    starts = []
    for at in range(count):
        middle = int((at + (turn * 0.37 + 0.5) % 1) / count * len(text))
        excerpt = " ".join(text[middle:middle + START_CHARS].split()[1:-1])  # the first and last words may be cut
        starts.append(f'{at + 1}. "{excerpt}"\n{ANGLES[kind][at % len(ANGLES[kind])]}'.strip())
    notes = ""
    if accepted:
        notes += "\nThese questions already exist. Do not ask about the same facts:\n" + "".join(f"- {question}\n" for question in accepted)
    if rejected:
        notes += "\nThese earlier questions were rejected. Avoid the same problems:\n" + "".join(
            f'- "{row["question"]}" Problem: {row["reason"]}\n' for row in rejected)
    return _fill((config.PROMPTS_DIR / "hard_generation.txt").read_text(encoding="utf-8"), {
        "TEXTBOOK": text, "COUNT": str(count), "KIND": KIND_RULES[kind], "STARTS": "\n\n".join(starts), "NOTES": notes,
    })


def judge_prompt(kind, draft, text):
    facts = "\n".join(f'{number}. {fact.fact} (quote: "{fact.quote}")' for number, fact in enumerate(draft.facts, 1))
    return _fill((config.PROMPTS_DIR / "hard_judge.txt").read_text(encoding="utf-8"), {
        "TEXTBOOK": text, "QUESTION": draft.question, "ANSWER": draft.answer, "FACTS": facts, "KIND": KIND_RULES[kind],
    })


def check_draft(kind, draft, places, text, llm):
    """Return (facts, None) for a good draft, or (None, what is wrong with it)."""
    if kind == "repeated":
        # Writers often list each place as its own fact. The judge finds the places itself, from the first one.
        draft = draft.model_copy(update={"facts": draft.facts[:1]})
    if problem := draft_problem(kind, draft, places, text):
        return None, problem
    try:
        verdict = llm.ask(config.JUDGE_MODEL, judge_prompt(kind, draft, text), HardVerdict, config.JUDGE_EFFORT)
    except InvalidReply as error:
        return None, f"Invalid reply: {error}"
    if problem := verdict_problem(verdict):
        return None, problem
    facts = collect_facts(draft, verdict, places)
    problem = fact_problem(kind, facts, places)
    return (None, problem) if problem else (facts, None)


def _map(function, items):
    """Run in parallel and keep the order. The first error cancels what has not started."""
    with ThreadPoolExecutor(config.QA_WORKERS) as pool:
        futures = [pool.submit(function, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def _write(kind, count, turn, text, accepted, rejected, llm):
    prompt = writer_prompt(kind, count, turn, text, accepted, rejected)
    try:
        return llm.ask(config.HARD_WRITER_MODEL, prompt, HardDrafts, config.QA_EFFORT, config.HARD_MAX_TOKENS).questions
    except InvalidReply:
        return []  # the next round asks for more


def fill_kind(kind, target, ready, places, text, llm):
    """Check the ready drafts, then write more in rounds until the kind is full. Return (questions, rejections, tried)."""
    accepted, rejections, tried, turn = [], [], 0, 0
    drafts = ready
    for round_number in range(config.HARD_ROUNDS + 1):
        if round_number:
            missing = ceil((target - len(accepted)) * SPARE)
            sizes = [min(config.HARD_BATCH_SIZE, missing - at) for at in range(0, missing, config.HARD_BATCH_SIZE)]
            known, recent = [question.question for question in accepted], rejections[-config.HARD_BATCH_SIZE:]
            jobs = [(size, turn + at) for at, size in enumerate(sizes)]
            turn += len(jobs)
            drafts = [draft for batch in _map(lambda job: _write(kind, *job, text, known, recent, llm), jobs) for draft in batch]
        tried += len(drafts)
        for draft, (facts, problem) in zip(drafts, _map(lambda draft: check_draft(kind, draft, places, text, llm), drafts)):
            if not problem:
                question = HardQuestion(id=f"{kind}_{len(accepted) + 1:02}", kind=kind, question=draft.question, answer=draft.answer, facts=facts)
                if any(_same_facts(question, other, places) for other in accepted):
                    problem = "Another question already asks about the same fact."
                else:
                    accepted.append(question)
            if problem:
                rejections.append({"kind": kind, "question": draft.question, "reason": problem})
        if len(accepted) >= target:
            break
    return accepted, rejections, tried


def repeated_drafts(places, cache_path=CACHE_PATH):
    """Return Step 5 drafts rejected because the answer was in several places, one per place in the document.

    Overlap between chunks also caused such rejections. Those do not count: the quote must be in the document twice.
    """
    rejected = json.loads((config.OUTPUT_DIR / "qa" / "rejected.json").read_text(encoding="utf-8"))
    rows = [row for group in rejected.values() for row in group]
    judged = {row["question"] for row in rows if row["reason"].startswith("Judge (answered elsewhere)")}
    repeated = {row["question"] for row in rows if "also appears in another passage" in row["reason"]}
    with closing(sqlite3.connect(cache_path)) as cache:
        replies = [json.loads(reply) for (reply,) in cache.execute("SELECT reply FROM replies ORDER BY key")]
    drafts = {reply["question"]: reply for reply in replies if {"question", "answer", "evidence"} <= reply.keys()}
    found = []
    for question in (judged | repeated) & drafts.keys():
        positions = places.positions(drafts[question]["evidence"])
        if positions and (question in judged or len(positions) > 1):
            found.append((positions[0], question not in judged, question))  # judged drafts first
    kept, last = [], None
    for position, _, question in sorted(found):
        draft = drafts[question]
        if last is None or position - last > SAME_PLACE_WORDS:
            quote = " ".join(draft["evidence"].split()[:QUOTE_WORDS[1]])
            kept.append(HardDraft(question=draft["question"], answer=draft["answer"], facts=[DraftFact(fact=draft["answer"], quote=quote)]))
            last = position
    return kept


def _same_facts(first, second, places):
    """Whether two questions ask about the same places in the document."""
    def spots(question):
        return [{position for quote in fact.quotes for position in places.positions(quote)} for fact in question.facts]

    one, two = spots(first), spots(second)
    return len(one) == len(two) and all(any(abs(a - b) <= 20 for other in two for a in group for b in other) for group in one)


def choose(questions, places, count):
    """Keep an even spread over the document when there are more questions than needed."""
    if len(questions) <= count:
        return questions
    ordered = sorted(questions, key=lambda question: min(places.positions(question.facts[0].quotes[0])))
    return [ordered[int((at + 0.5) * len(ordered) / count)] for at in range(count)]


def estimate_cost(target, ready, text):
    """Return a rough cost in dollars, ignoring cached replies. Assumes that two of every three written are kept."""
    size = count_tokens(text) + 1500
    judge_in, judge_out = config.LLM_PRICES[config.JUDGE_MODEL]
    writer_in, writer_out = config.LLM_PRICES[config.HARD_WRITER_MODEL]
    written = 0
    for kind in KINDS:
        written += ceil(1.5 * max(target - (len(ready) // 4 if kind == "repeated" else 0), 0))  # a quarter of the ready drafts passed the trial
    calls = ceil(written / config.HARD_BATCH_SIZE)
    writing = calls * size * writer_in + written * WRITER_TOKENS_PER_QUESTION * writer_out
    judging = (len(ready) + written) * (size * judge_in + JUDGE_REPLY_TOKENS * judge_out)
    return (writing + judging) / 1_000_000


def apply_review(questions, path):
    """Remove what the author rejected by hand. Questions are matched by their text."""
    if not path.exists():
        return questions
    review = json.loads(path.read_text(encoding="utf-8"))
    rejected = {row["question"] for row in review["rejected"]}
    removed = {(row["question"], row["quote"]) for row in review["removed_facts"]}
    kept = []
    for question in questions:
        if question.question not in rejected:
            facts = [fact for fact in question.facts if not any((question.question, quote) in removed for quote in fact.quotes)]
            kept.append(question.model_copy(update={"facts": facts}))
    return kept


def _save(questions, rejections):
    folder = config.OUTPUT_DIR / "hard"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "questions.jsonl").write_text("".join(f"{question.model_dump_json()}\n" for question in questions), encoding="utf-8")
    (folder / "rejected.json").write_text(json.dumps(rejections, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# {len(questions)} hard questions to review", "",
             "For each one: could a restaurant worker ask it, is the answer right, and do the quotes support it?", ""]
    for number, question in enumerate(questions, 1):
        lines += [f"## {number}. {question.kind.replace('_', ' ')}", "", f"- **Question:** {question.question}", f"- **Answer:** {question.answer}"]
        for fact in question.facts:
            lines += [f"- **Fact:** {fact.fact}", *(f"  - \"{quote}\"" for quote in fact.quotes)]
        lines += ["- [ ] OK", ""]
    (folder / "review.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_set(pdf_path, console=None, llm=None):
    console = console or Console()
    document = parse(pdf_path)
    places = Places(document.text, {name: chunk_document(document, chunking) for name, chunking in config.CHUNKING_CONFIGS.items()})
    ready = repeated_drafts(places)
    dollars = estimate_cost(config.HARD_PER_KIND, ready, document.text)
    console.print(f"Rough estimate without cached replies: ${dollars:.2f}. Spending limit: ${config.MAX_HARD_COST:.2f}.")
    if dollars > config.MAX_HARD_COST:
        raise ValueError("the estimate is over MAX_HARD_COST in src/config.py.")
    llm = llm or StructuredLLM(config.MAX_HARD_COST)
    accepted, rejections, tried = {}, [], {}
    try:
        for kind in KINDS:
            accepted[kind], rejected, tried[kind] = fill_kind(
                kind, config.HARD_PER_KIND, ready if kind == "repeated" else [], places, document.text, llm)
            rejections += rejected
            console.print(f"{kind}: {len(accepted[kind])} accepted from {tried[kind]} drafts")
    finally:
        console.print(f"API calls: {llm.api_calls}, from cache: {llm.cached_calls}, cost: ${llm.cost:.3f}")
        llm.close()
    chosen = {kind: choose(group, places, config.HARD_PER_KIND) for kind, group in accepted.items()}
    questions = [question for group in chosen.values() for question in group]
    reviewed = apply_review(questions, config.DATA_DIR / "hard_review.json")
    if len(reviewed) < len(questions):
        console.print(f"Rejected by hand (data/hard_review.json): {len(questions) - len(reviewed)}. Questions left: {len(reviewed)}.")
    _save(reviewed, rejections)

    table = Table(title="Hard questions")
    for column in ("Kind", "Tried", "Accepted", "Kept", "Drafts rejected", "Avg right chunks"):
        table.add_column(column)
    for kind, group in chosen.items():
        sizes = [len(set.union(*by_fact)) for question in group for by_fact in places.right_chunks(question.facts).values()]
        table.add_row(
            kind, str(tried[kind]), str(len(accepted[kind])), str(len(group)),
            str(sum(row["kind"] == kind for row in rejections)), f"{sum(sizes) / len(sizes):.1f}" if sizes else "n/a",
        )
    console.print(table)
    short = [kind for kind, group in chosen.items() if len(group) < config.HARD_PER_KIND]
    if short:
        console.print(f"Fewer than {config.HARD_PER_KIND} questions: {', '.join(short)}.", style="bold")
    questions = reviewed
    console.print(f"Review every question before any search runs on them: {config.OUTPUT_DIR / 'hard' / 'review.md'}")
    return questions

"""Pydantic models for every record the pipeline stores or evaluates."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

ParserName = Literal["pdfplumber", "pypdf", "pymupdf"]
ChunkerName = Literal["fixed_size", "sentence", "semantic"]
QuestionType = Literal["factual", "conceptual", "comparative"]
Score = Annotated[float, Field(ge=0, le=1)]


def _not_blank(text):
    if not text.strip():
        raise ValueError("must not be blank")
    return text


# Checked in code, not with a regex pattern: providers apply a schema's pattern to the whole reply,
# so "\\S" made the model answer with a single character.
NonBlank = Annotated[str, AfterValidator(_not_blank)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkingConfig(StrictModel):
    """chunk_size and overlap are in characters (fixed_size), sentences, bullets or table rows (sentence), or tokens (semantic)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parser: ParserName
    chunker: ChunkerName
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_chunk(self):
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self

    @property
    def slug(self) -> str:
        return f"{self.parser}_{self.chunker}_chunk_size{self.chunk_size}_overlap{self.overlap}"


class ChunkMetadata(StrictModel):
    chunk_size: int
    overlap: int
    parser: ParserName


class Chunk(StrictModel):
    id: NonBlank
    text: NonBlank
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int
    method: ChunkerName
    metadata: ChunkMetadata

    @model_validator(mode="after")
    def offsets_match_text(self):
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("end_char - start_char must equal the text length")
        return self


class QAMetadata(StrictModel):
    source_page: int = Field(ge=1)
    chunk_method: ChunkerName
    question_type: QuestionType
    synthetic: bool = True
    generation_method: str
    evidence: str = ""  # exact words from the chunk that prove the answer
    slot: int | None = None  # position in the document, comparable between configs


class QADraft(StrictModel):
    """What the question writer returns. The chunk ID is added by code, never by the model."""

    question: NonBlank
    answer: NonBlank
    evidence: NonBlank
    question_type: QuestionType


class QAVerdict(StrictModel):
    reason: str  # first, so the judge explains itself before it decides
    answerable: bool
    answer_correct: bool
    specific: bool
    natural: bool
    other_passages: list[int]


class PassageVerdict(StrictModel):
    passage: int
    reason: str  # first, so the judge explains itself before it decides
    same_situation: bool
    complete: bool
    evidence: str


class PoolVerdicts(StrictModel):
    verdicts: list[PassageVerdict]


class DraftFact(StrictModel):
    fact: NonBlank
    quote: NonBlank


class HardDraft(StrictModel):
    question: NonBlank
    answer: NonBlank
    facts: list[DraftFact] = Field(min_length=1)


class HardDrafts(StrictModel):
    questions: list[HardDraft]


class FactPlaces(StrictModel):
    fact: int
    quotes: list[str]


class HardVerdict(StrictModel):
    reason: str  # first, so the judge explains itself before it decides
    natural: bool
    fits_kind: bool
    specific: bool
    answer_correct: bool
    needs_every_fact: bool
    places: list[FactPlaces]


class HardFact(StrictModel):
    fact: NonBlank
    quotes: list[NonBlank] = Field(min_length=1)  # any one of them states the fact


class HardQuestion(StrictModel):
    """A question of the hard set. A search answers it when it finds every fact."""

    id: NonBlank
    kind: Literal["repeated", "several_chunks", "staff_wording"]
    question: NonBlank
    answer: NonBlank
    facts: list[HardFact] = Field(min_length=1)


class QAExample(StrictModel):
    question: NonBlank
    answer: NonBlank
    # Strict 1:1 mapping: exactly one ground-truth chunk per question.
    relevant_chunk_ids: list[NonBlank] = Field(min_length=1, max_length=1)
    metadata: QAMetadata


class Metrics(StrictModel):
    recall_at_k: dict[int, Score]
    precision_at_k: dict[int, Score]
    mrr: Score
    map_score: Score
    ndcg_at_k: dict[int, Score]
    total_queries: int = Field(gt=0)
    avg_retrieval_time: float = Field(ge=0)


class ExperimentResult(StrictModel):
    experiment_id: NonBlank
    embedding_model: str
    chunking_method: str
    retrieval_method: str
    use_reranking: bool = False
    metrics: Metrics


class ParserFact(StrictModel):
    """Text a parser must keep together: `parts` in order, without `rivals` from other rows or sections."""

    page: int = Field(ge=1)
    parts: list[NonBlank] = Field(min_length=1)
    rivals: list[NonBlank]


class ParserFacts(StrictModel):
    pdf: NonBlank
    facts: list[ParserFact]

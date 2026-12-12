"""Normalizer registry that maps dataset-native rows into the trainer pair schema.

The trainer consumes exactly one row shape: the required fields ``query``,
``positive``, ``source`` and ``source_id``, plus the optional ``query_id`` and
``group_id``. Every dataset that feeds the trainer therefore needs one
normalizer that turns a row of that dataset into the pair shape, or reports that
the row is unusable.

``NORMALIZERS`` is the whole mapping table. Adding a dataset is one entry: a
function that takes the raw row and the source label of the mix and returns a
pair dict or ``None`` for a row that cannot be used. The registry also resolves
aliases and can infer a normalizer from a dataset name, so a mix is free to
name its sources as it likes.

Two identity rules keep a later split document-disjoint:

* ``source`` is the label the operator gave the dataset in the mix, so every
  row of a mix can be audited by source name.
* ``source_id`` is the dataset-native document identity, namespaced by the
  dataset it came from, so two datasets that share an id space cannot collide.

This module never fetches anything. Loading a dataset is the caller's job,
which keeps the registry usable offline and inside tests.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

Pair = dict[str, Any]
Normalizer = Callable[[Mapping[str, Any], str], Pair | None]

MIN_QUERY_CHARS = 4
MAX_QUERY_CHARS = 20_000
MAX_POSITIVE_CHARS = 200_000
MIN_STRIP_QUERY_TOKENS = 3
MIN_POSITIVE_CHARS = 32

STRIP_DROP_REASONS: Counter[str] = Counter()

_FABLE_CODE_BLOCK = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.DOTALL)
_FABLE_TOOL_CALL = re.compile(
    r"<tool_call\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[\u200b]*tool_call>",
    re.DOTALL,
)
_FABLE_ASSISTANT_PREAMBLE = re.compile(
    r"^You are a helpful and harmless assistant\..*?"
    r"You must use ```[a-z]+ for just the final solution code block.*?```\s*",
    re.DOTALL | re.IGNORECASE,
)
_FABLE_NOTE = re.compile(r"<note>.*?</note>", re.DOTALL)
_FABLE_UPLOADED_FILES = re.compile(r"<uploaded_files>.*?</uploaded_files>", re.DOTALL)
_FABLE_SYSTEM_PREFIX = re.compile(r"^(?:System|Instructions)\s*:\s*", re.IGNORECASE)
_FABLE_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FABLE_REASONING_SUMMARY = re.compile(r"<reasoning_summary>.*?</reasoning_summary>", re.DOTALL)
_FABLE_CAT_PREFIX = re.compile(r"^\s*\d+\s+(.*)$")
_CODE_HINT = re.compile(
    r"(?im)^\s*(?:def |class |function |struct |impl |pub fn |fn |import |from .+ import |"
    r"local |return |SELECT |WITH |CREATE TABLE|#include|public |private |const |let )"
)
_DOCSTRING_SECTIONS = ("Args:", "Arguments:", "Returns:", "Examples:", "Example:", "-----")


class UnknownNormalizerError(ValueError):
    """Raised when a dataset name has no registered normalizer."""


def _text(value: object) -> str:
    """Return a stripped string field, or an empty string for anything else."""
    if isinstance(value, str):
        return value.strip()
    return ""


def _identifier(value: object) -> str:
    """Return a stable string identity, accepting numeric identifiers."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    return _text(value)


def _first_text(value: object) -> str:
    """Return the first non-empty string of a string or a sequence of strings."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _text(item)
            if found:
                return found
    return ""


def _joined_text(value: object) -> str:
    """Return a text field, joining a sequence of tokens with single spaces."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return " ".join(parts)
    return ""


def _stable_hash(*parts: str) -> str:
    """Return a stable content hash for a document identity."""
    digest = hashlib.sha256("\x00".join(part.strip() for part in parts).encode("utf-8"))
    return digest.hexdigest()


def make_pair(
    query: object,
    positive: object,
    source: object,
    source_id: object,
    *,
    query_id: object | None = None,
    group_id: object | None = None,
) -> Pair | None:
    """Build one pair row, or return ``None`` when the row cannot be used.

    The query and the positive document both have to be non-empty strings, and
    the source and the source id have to name the document, because the split
    groups its rows by them. A row that fails any of those checks is unusable
    and the caller drops it.
    """
    query_text = _text(query)
    positive_text = _text(positive)
    source_name = _identifier(source)
    document_id = _identifier(source_id)
    if not source_name or not document_id:
        return None
    if len(query_text) < MIN_QUERY_CHARS or len(query_text) > MAX_QUERY_CHARS:
        return None
    if not positive_text or len(positive_text) > MAX_POSITIVE_CHARS:
        return None
    pair: Pair = {
        "query": query_text,
        "positive": positive_text,
        "source": source_name,
        "source_id": document_id,
    }
    query_identity = _identifier(query_id)
    if query_identity:
        pair["query_id"] = query_identity
    group_identity = _identifier(group_id)
    if group_identity:
        pair["group_id"] = group_identity
    return pair


def _looks_like_code(text: str) -> bool:
    """Use conservative lexical evidence that a passage is code rather than prose."""
    value = text.strip()
    if len(value) < 40:
        return False
    if _CODE_HINT.search(value):
        return True
    punctuation = sum(value.count(token) for token in ("{", "}", "(", ")", ";"))
    return punctuation >= 8


def _fable_messages(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse the normalized message array of a Fable trace row."""
    raw = row.get("messages")
    if isinstance(raw, list):
        items: list[Any] = raw
    else:
        text = _text(raw)
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return []
        items = parsed if isinstance(parsed, list) else []
    return [item for item in items if isinstance(item, dict)]


def _fable_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the source-specific metadata of a Fable trace row."""
    raw = row.get("metadata")
    if isinstance(raw, Mapping):
        return dict(raw)
    text = _text(raw)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _fable_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the first substantive user message of a trace."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = _text(message.get("content"))
        if content:
            return content
    return ""


def _clean_fable_query(text: str) -> str:
    """Strip the dataset wrappers from a trace request, keeping the information need."""
    value = text.strip().strip('"')
    value = _FABLE_NOTE.sub("", value)
    value = _FABLE_UPLOADED_FILES.sub("", value)
    value = _FABLE_ASSISTANT_PREAMBLE.sub("", value)
    value = _FABLE_SYSTEM_PREFIX.sub("", value)
    return "\n".join(line.rstrip() for line in value.strip().splitlines())


def _fable_code_blocks(text: str) -> list[str]:
    """Return the fenced code blocks of one message."""
    value = _FABLE_THINK.sub("", text)
    value = _FABLE_REASONING_SUMMARY.sub("", value)
    blocks = [block.strip() for block in _FABLE_CODE_BLOCK.findall(value)]
    return [block for block in blocks if _looks_like_code(block)]


def _fable_tool_arguments(raw: str) -> dict[str, Any]:
    """Parse the JSON arguments of a normalized tool call."""
    try:
        parsed = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _fable_tool_blocks(text: str) -> list[str]:
    """Return the code carried by the tool calls of one assistant message."""
    blocks: list[str] = []
    for match in _FABLE_TOOL_CALL.finditer(text):
        arguments = _fable_tool_arguments(match.group(2))
        for field in ("new_str", "insert_str", "content", "patch"):
            value = arguments.get(field)
            if isinstance(value, str) and _looks_like_code(value):
                blocks.append(value.strip())
        command = arguments.get("command")
        if isinstance(command, str):
            blocks.extend(_fable_code_blocks(command))
    return blocks


def _clean_tool_output(text: str) -> str:
    """Strip the line-number prefixes of an observed repository fragment."""
    lines: list[str] = []
    for line in text.splitlines():
        match = _FABLE_CAT_PREFIX.match(line)
        lines.append(match.group(1) if match else line)
    return "\n".join(line.rstrip() for line in lines)


def normalize_fable_trace(row: Mapping[str, Any], source: str) -> Pair | None:
    """Normalize one Fable agent-trace row into a retrieval pair.

    A Fable row holds a whole session: the request, the assistant answer and
    the tools it used. The query is the request, the positive document is the
    code the session produced, and the session identity groups every passage of
    that session so a later split cannot cut a session in half.
    """
    messages = _fable_messages(row)
    if not messages:
        return None
    native_source = _text(row.get("source"))
    if not native_source:
        return None
    metadata = _fable_metadata(row)
    session_id = _identifier(row.get("session_id")) or _stable_hash(
        native_source, _text(row.get("messages"))
    )
    request = _first_text(metadata.get("question")) or _fable_user_text(messages)
    query = _clean_fable_query(request)
    if not query:
        return None
    blocks: list[str] = []
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = _text(message.get("content"))
        blocks.extend(_fable_code_blocks(content))
        blocks.extend(_fable_tool_blocks(content))
        if blocks:
            break
    if not blocks:
        for message in messages:
            if message.get("role") != "tool":
                continue
            candidate = _clean_tool_output(_text(message.get("content")))
            if _looks_like_code(candidate):
                blocks.append(candidate)
    positive = ""
    for block in blocks:
        if len(block) <= MAX_POSITIVE_CHARS:
            positive = block
            break
    if not positive:
        return None
    return make_pair(
        query,
        positive,
        source,
        f"{native_source}:{_stable_hash(native_source, positive)}",
        query_id=session_id,
        group_id=f"{native_source}:{session_id}",
    )


def _entry_text(entry: Mapping[str, Any], *fields: str) -> str:
    """Return the first non-empty text of the named fields of a row."""
    for field in fields:
        found = _first_text(entry.get(field))
        if found:
            return found
    return ""


def _ms_marco_passages(row: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return the (document id, passage text) candidates of one MS MARCO row."""
    candidates: list[tuple[str, str]] = []

    def add(document_id: object, text: object) -> None:
        passage = _text(text)
        if not passage:
            return
        identifier = _identifier(document_id) or _stable_hash("ms-marco", passage)
        candidates.append((identifier, passage))

    positives = row.get("positive_passages")
    if isinstance(positives, list):
        for entry in positives:
            if isinstance(entry, Mapping):
                add(
                    entry.get("passage_id", entry.get("id")),
                    _entry_text(entry, "passage_text", "text", "content", "body"),
                )
    passages = row.get("passages")
    if isinstance(passages, Mapping):
        texts = passages.get("passage_text")
        identifiers = passages.get("passage_id")
        text_list = list(texts) if isinstance(texts, list) else []
        id_list = list(identifiers) if isinstance(identifiers, list) else []
        relevant = row.get("relevant_passage_ids")
        wanted = {str(item) for item in relevant} if isinstance(relevant, list) else None
        for index, text in enumerate(text_list):
            identifier = id_list[index] if index < len(id_list) else None
            if wanted is not None and _identifier(identifier) not in wanted:
                continue
            add(identifier, text)
    elif isinstance(passages, list):
        for entry in passages:
            if isinstance(entry, Mapping):
                add(
                    entry.get("passage_id", entry.get("id")),
                    _entry_text(entry, "passage_text", "text", "content", "body"),
                )
    triples = row.get("positives")
    if isinstance(triples, Mapping):
        for identifier in sorted(triples):
            add(identifier, triples[identifier])
    return candidates


def normalize_ms_marco(row: Mapping[str, Any], source: str) -> Pair | None:
    """Normalize one MS MARCO passage-ranking row into a retrieval pair.

    The row holds a query and its passages. The positive document is the first
    passage of the row, and the passage id is the document identity, so the
    same passage reached from another query stays the same document.
    """
    query = _text(row.get("query"))
    if not query:
        return None
    passages = _ms_marco_passages(row)
    if not passages:
        return None
    document_id, passage = passages[0]
    return make_pair(
        query,
        passage,
        source,
        f"ms-marco:{document_id}",
        query_id=_identifier(row.get("query_id")) or None,
    )


def _natural_questions_answer(row: Mapping[str, Any]) -> str:
    """Return the answer passage of one Natural Questions row."""
    answer = _first_text(row.get("answer")) or _first_text(row.get("answers"))
    if answer:
        return answer
    annotations = row.get("annotations")
    if isinstance(annotations, Mapping):
        candidates = annotations.get("long_answer_candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, Mapping):
                    text = _text(candidate.get("candidate_text"))
                    if text:
                        return text
        short_answers = annotations.get("short_answers")
        if isinstance(short_answers, list):
            for candidate in short_answers:
                if isinstance(candidate, Mapping):
                    text = _text(candidate.get("text"))
                    if text:
                        return text
    return _text(row.get("long_answer"))


def _natural_questions_title(row: Mapping[str, Any]) -> str:
    """Return the page title of one Natural Questions row."""
    document = row.get("document")
    if isinstance(document, Mapping):
        title = _text(document.get("title"))
        if title:
            return title
    return _text(row.get("title"))


def normalize_natural_questions(row: Mapping[str, Any], source: str) -> Pair | None:
    """Normalize one Natural Questions row into a retrieval pair.

    The query is the question and the positive document is the answer passage.
    The page title, when the row carries one, groups the questions about the
    same page into one split partition.
    """
    question = row.get("question")
    query = _text(question.get("text")) if isinstance(question, Mapping) else _text(question)
    if not query:
        return None
    answer = _natural_questions_answer(row)
    if not answer:
        return None
    title = _natural_questions_title(row)
    return make_pair(
        query,
        answer,
        source,
        f"nq:{_stable_hash('natural-questions', answer)}",
        group_id=f"nq:{_stable_hash('natural-questions', title)}" if title else None,
    )


def _hotpot_context(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return the (titles, passages) of the context of one HotpotQA row."""
    context = row.get("context")
    titles: list[str] = []
    passages: list[str] = []
    if isinstance(context, Mapping):
        raw_titles = context.get("title")
        raw_sentences = context.get("sentences")
        titles = [str(item) for item in raw_titles] if isinstance(raw_titles, list) else []
        if isinstance(raw_sentences, list):
            for entry in raw_sentences:
                if isinstance(entry, list):
                    passages.append(" ".join(str(part) for part in entry))
                else:
                    passages.append(str(entry))
    elif isinstance(context, list):
        for entry in context:
            if not isinstance(entry, Mapping):
                continue
            titles.append(_text(entry.get("title")))
            sentences = entry.get("sentences")
            if isinstance(sentences, list):
                passages.append(" ".join(str(part) for part in sentences))
            else:
                passages.append(_text(sentences))
    return titles, passages


def _hotpot_supporting_titles(row: Mapping[str, Any]) -> set[str]:
    """Return the titles that the supporting facts of one HotpotQA row name."""
    facts = row.get("supporting_facts")
    if isinstance(facts, Mapping):
        raw_titles = facts.get("title")
        if isinstance(raw_titles, list):
            return {str(item) for item in raw_titles}
    if isinstance(facts, list):
        titles: set[str] = set()
        for entry in facts:
            if isinstance(entry, Mapping):
                title = _text(entry.get("title"))
                if title:
                    titles.add(title)
        return titles
    return set()


def normalize_hotpotqa(row: Mapping[str, Any], source: str) -> Pair | None:
    """Normalize one HotpotQA row into a retrieval pair.

    The query is the question and the positive document is the supporting
    passage of the multi-hop answer, falling back to the answer itself when the
    row carries no context. The supporting titles group the rows about the
    same pages together.
    """
    query = _text(row.get("question"))
    if not query:
        return None
    titles, passages = _hotpot_context(row)
    supporting = _hotpot_supporting_titles(row)
    selected = [
        passage for title, passage in zip(titles, passages, strict=False) if title in supporting
    ]
    if not selected:
        selected = passages
    positive = "\n\n".join(part for part in selected if part).strip()
    if not positive:
        positive = _text(row.get("answer"))
    if not positive:
        return None
    group = "|".join(sorted(title for title in titles if title)) or _identifier(row.get("id"))
    return make_pair(
        query,
        positive,
        source,
        f"hotpotqa:{_stable_hash('hotpotqa', positive)}",
        query_id=_identifier(row.get("id")) or None,
        group_id=f"hotpotqa:{group}" if group else None,
    )


def _codesearchnet_docstring(row: Mapping[str, Any]) -> str:
    """Return the docstring text of one CodeSearchNet row.

    The corpus ships the same field under two names: the JSONL dumps carry
    ``docstring`` and ``docstring_tokens``, the parquet shards carry
    ``func_documentation_string`` and ``func_documentation_tokens``.
    """
    for field in ("docstring", "func_documentation_string"):
        text = _joined_text(row.get(field))
        if text:
            return text
    for field in ("docstring_tokens", "func_documentation_tokens"):
        text = _joined_text(row.get(field))
        if text:
            return text
    return ""


def _codesearchnet_query(row: Mapping[str, Any]) -> str:
    """Return the docstring summary of one CodeSearchNet row."""
    docstring = _codesearchnet_docstring(row)
    if not docstring:
        return ""
    for marker in _DOCSTRING_SECTIONS:
        index = docstring.find(marker)
        if index > 0:
            docstring = docstring[:index]
    return docstring.strip()


def strip_query_text(positive: str, query: str) -> str | None:
    """Remove the query text from the positive document, or refuse.

    The match is whitespace tolerant: the non-empty tokens of the query are
    escaped and joined with ``\\s+``, so a docstring that was re-wrapped or
    re-indented inside the function still matches. A query with fewer than
    ``MIN_STRIP_QUERY_TOKENS`` tokens is refused, because such a short needle
    could delete arbitrary code. A query that is not found is refused, as is a
    remainder shorter than ``MIN_POSITIVE_CHARS``, because that remainder is
    too short to stand on its own as a document.
    """
    tokens = [token for token in query.split() if token]
    if len(tokens) < MIN_STRIP_QUERY_TOKENS:
        STRIP_DROP_REASONS["short_query"] += 1
        return None
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
    match = pattern.search(positive)
    if match is None:
        STRIP_DROP_REASONS["query_not_found"] += 1
        return None
    remainder = (positive[: match.start()] + " " + positive[match.end() :]).strip()
    if len(remainder) < MIN_POSITIVE_CHARS:
        STRIP_DROP_REASONS["positive_too_short"] += 1
        return None
    return remainder


def containment_rate(pairs_iterable: Iterable[Mapping[str, Any]]) -> float:
    """Return the share of pairs whose normalized query is inside its positive.

    Both texts are normalized by collapsing every whitespace run into one
    space before the substring test, so only real textual containment counts.
    An empty iterable has a containment rate of ``0.0``. This module never
    imports torch, so the measurement runs anywhere the trainer does.
    """
    total = 0
    contained = 0
    for pair in pairs_iterable:
        total += 1
        query = " ".join(str(pair.get("query", "")).split())
        positive = " ".join(str(pair.get("positive", "")).split())
        if query and query in positive:
            contained += 1
    return contained / total if total else 0.0


def normalize_codesearchnet(row: Mapping[str, Any], source: str) -> Pair | None:
    """Normalize one CodeSearchNet row into a retrieval pair.

    The query is the docstring of the function and the positive document is the
    function body with that docstring excised, so the query text is not
    literally contained in its own positive document. Rows whose stripped body
    is unusable are dropped and counted in ``STRIP_DROP_REASONS``. The
    repository groups the functions of one project together.

    The parquet shards and the JSONL dumps name the same fields differently, so
    both shapes are read: ``repository_name`` and ``func_path_in_repository``
    beside ``repository`` and ``path``, and the documentation string beside the
    docstring. The function name and the body join the document identity of a
    shard row, because a shard carries no ``sha1``: one file holds several
    functions, and a getter and a setter of one name hold different bodies, so
    an identity of the file alone would give one identity two documents.
    """
    query = _codesearchnet_query(row)
    positive = _first_text(
        [row.get("whole_func_string"), row.get("code"), row.get("func_code_string")]
    )
    if not query or not positive:
        return None
    stripped_positive = strip_query_text(positive, query)
    if stripped_positive is None:
        return None
    repository = _identifier(row.get("repository")) or _identifier(row.get("repository_name"))
    path = _text(row.get("path")) or _text(row.get("func_path_in_repository"))
    function = _text(row.get("func_name"))
    identifier = _identifier(row.get("sha1")) or _stable_hash(
        "codesearchnet", repository, path, function, positive
    )
    return make_pair(
        query,
        stripped_positive,
        source,
        f"codesearchnet:{identifier}",
        query_id=identifier or None,
        group_id=f"codesearchnet:{repository}" if repository else None,
    )


def normalize_pairs(row: Mapping[str, object], source_label: str) -> Pair | None:
    """Accept a row that is already in the trainer's pair schema.

    Some corpora are shipped pre-paired, for example the calibrated
    fable-code-retrieval set. Re-normalizing those through a trace parser would
    drop the curated positive and the document identity, so this normalizer only
    re-validates the row and passes the identities through. A row missing the
    query, the positive or the document identity is rejected.
    """
    return make_pair(
        row.get("query"),
        row.get("positive"),
        row.get("source") or source_label,
        row.get("source_id"),
        query_id=row.get("query_id"),
        group_id=row.get("group_id"),
    )


def normalize_code_passage(row: Mapping[str, object], source_label: str) -> Pair | None:
    """Accept a curated code-retrieval row that carries a passage rather than a positive.

    The calibrated code corpora use this shape: a natural language query, a code
    passage, a source label and a pair id. The passage is the positive document
    and the pair id is the document identity.
    """
    return make_pair(
        row.get("query"),
        row.get("passage") or row.get("text") or row.get("positive"),
        row.get("source") or source_label,
        row.get("pair_id") or row.get("chunk_id") or row.get("source_id"),
        query_id=row.get("query_id"),
        group_id=row.get("group_id") or row.get("repo"),
    )


NORMALIZERS: dict[str, Normalizer] = {
    "fable": normalize_fable_trace,
    "pairs": normalize_pairs,
    "code-passage": normalize_code_passage,
    "ms-marco": normalize_ms_marco,
    "natural-questions": normalize_natural_questions,
    "hotpotqa": normalize_hotpotqa,
    "codesearchnet": normalize_codesearchnet,
}

NORMALIZER_ALIASES: dict[str, str] = {
    "fable-trace": "fable",
    "fable-traces": "fable",
    "fable-agents": "fable",
    "msmarco": "ms-marco",
    "ms-marco-passage": "ms-marco",
    "ms-marco-passages": "ms-marco",
    "nq": "natural-questions",
    "nq-open": "natural-questions",
    "natural_questions": "natural-questions",
    "natural-questions-open": "natural-questions",
    "hotpot": "hotpotqa",
    "hotpot-qa": "hotpotqa",
    "code-search-net": "codesearchnet",
    "code_search_net": "codesearchnet",
    "csn": "codesearchnet",
}

_NORMALIZER_HINTS: tuple[tuple[str, str], ...] = (
    ("fable", "fable"),
    ("msmarco", "ms-marco"),
    ("ms-marco", "ms-marco"),
    ("natural_questions", "natural-questions"),
    ("nq_open", "natural-questions"),
    ("hotpot", "hotpotqa"),
    ("code_search_net", "codesearchnet"),
    ("code-search-net", "codesearchnet"),
    ("codesearchnet", "codesearchnet"),
)


def resolve_normalizer(name: str) -> Normalizer:
    """Return the normalizer registered under a dataset name or one of its aliases."""
    key = name.strip().casefold()
    key = NORMALIZER_ALIASES.get(key, key)
    try:
        return NORMALIZERS[key]
    except KeyError as exc:
        raise UnknownNormalizerError(
            f"no normalizer named {name!r}; known normalizers: {', '.join(sorted(NORMALIZERS))}"
        ) from exc


def suggest_normalizer(*candidates: str) -> str | None:
    """Infer a normalizer name from dataset names, or None when nothing matches."""
    for candidate in candidates:
        key = candidate.strip().casefold()
        if not key:
            continue
        if key in NORMALIZERS:
            return key
        if key in NORMALIZER_ALIASES:
            return NORMALIZER_ALIASES[key]
        for hint, normalizer in _NORMALIZER_HINTS:
            if hint in key:
                return normalizer
    return None


def normalize_row(
    row: Mapping[str, Any],
    source: str,
    *,
    normalizer: Normalizer | None = None,
) -> Pair | None:
    """Normalize one dataset row into a pair, or None when the row is unusable.

    The source label is written into the pair, which is what makes a mix
    auditable by source name. When no normalizer is given, the source label
    names the normalizer.
    """
    chosen = normalizer if normalizer is not None else resolve_normalizer(source)
    pair = chosen(row, source)
    if pair is None:
        return None
    if any(field not in pair for field in ("query", "positive", "source", "source_id")):
        return None
    return pair

"""Stage 1: classify. Local, ~5ms, zero tokens, no model call.

Two implementations behind one signature:

  * `knn_classifier`  -- pgvector kNN over labeled exemplars. The real one.
  * `lexical_classifier` -- a deterministic feature classifier used until the
    exemplar table has been populated.

The lexical one is NOT presented as equivalent. It returns honest, deliberately
modest confidences, which means that on anything it is unsure about the router
falls open to `general` rather than guessing -- the required behaviour when the
classifier is degraded. A classifier outage must degrade, never guess.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from switchboard.router.types import RequestFeatures

# Difficulty is an ordinal proxy, not a measurement. It exists so an index cell is
# keyed on something that correlates with how hard the request is, and it is
# deliberately coarse: pretending to resolve five levels from surface features
# would be false precision.
_LONG_CTX = 32_000
_VERY_LONG_CTX = 120_000

_PATTERNS: Sequence[tuple[str, re.Pattern, float]] = (
    ("sql", re.compile(r"\b(select|insert into|update\s+\w+\s+set|delete from|join|group by|"
                       r"cte|schema|query)\b.*\b(table|column|row|database|sql)\b", re.I | re.S), 0.72),
    ("sql", re.compile(r"```sql|\bSELECT\b.+\bFROM\b", re.S), 0.80),
    ("code_review", re.compile(r"\b(review|critique|find (the )?bugs?|code smell|refactor this|"
                               r"what'?s wrong with)\b", re.I), 0.68),
    ("code_gen", re.compile(r"\b(write|implement|create|generate|add)\b.{0,40}\b(function|class|"
                            r"method|script|endpoint|component|test|module)\b", re.I), 0.74),
    ("code_gen", re.compile(r"```(python|js|ts|go|rust|java|c\+\+|csharp)", re.I), 0.70),
    ("structured_extract", re.compile(r"\b(extract|parse|return (only )?json|json schema|"
                                      r"respond with json|fill (in )?the fields?)\b", re.I), 0.76),
    ("long_summarize", re.compile(r"\b(summari[sz]e|tl;?dr|key points|condense|digest)\b", re.I), 0.72),
    ("tool_loop", re.compile(r"\b(use the tools?|call the api|then call|step by step until|"
                             r"keep going until|agent(ic)?)\b", re.I), 0.62),
    ("classify_route", re.compile(r"\b(classify|categori[sz]e|label|which category|"
                                  r"is this a\b.{0,30}\?)\b", re.I), 0.70),
)


def _difficulty(req: RequestFeatures, task: str) -> int:
    d = 3
    if req.prompt_tokens >= _VERY_LONG_CTX:
        d += 2
    elif req.prompt_tokens >= _LONG_CTX:
        d += 1
    if req.tools or req.parallel_tools:
        d += 1
    if task in ("classify_route", "structured_extract") and req.prompt_tokens < 2_000:
        d -= 1
    return max(1, min(5, d))


def lexical_classifier(req: RequestFeatures) -> tuple[str, float, int]:
    text = req.text or ""

    # Structural signals beat lexical ones: a request carrying a schema IS a
    # structured extraction regardless of how it is worded, and a tool array is
    # not something the wording can contradict.
    if req.schema or req.strict_schema:
        return "structured_extract", 0.85, _difficulty(req, "structured_extract")
    if req.tools:
        return "tool_loop", 0.78, _difficulty(req, "tool_loop")
    if req.prompt_tokens >= _VERY_LONG_CTX:
        return "long_summarize", 0.70, _difficulty(req, "long_summarize")

    best, best_conf = "general", 0.0
    for task, pattern, conf in _PATTERNS:
        if conf > best_conf and pattern.search(text):
            best, best_conf = task, conf

    if best_conf == 0.0:
        # Explicitly below any sane min_conf, so the router fails open rather than
        # asserting "general" as though it were a positive classification.
        return "general", 0.30, _difficulty(req, "general")
    return best, best_conf, _difficulty(req, best)


KNN_SQL = """
SELECT task_type_id, difficulty, 1 - (embedding <=> %s::halfvec) AS sim
FROM exemplar
ORDER BY embedding <=> %s::halfvec
LIMIT %s
"""


def knn_classifier(
    embed: Callable[[str], Sequence[float]], k: int = 15
) -> Callable[[RequestFeatures], tuple[str, float, int]]:
    """pgvector kNN over labeled exemplars.

    Confidence is the similarity-weighted vote share of the winning label, not
    the raw top-1 similarity: a request that sits equidistant between two task
    types should read as LOW confidence and fail open, which top-1 similarity
    would happily report as high.
    """
    from switchboard import db

    def classify(req: RequestFeatures) -> tuple[str, float, int]:
        if not req.text:
            return lexical_classifier(req)
        vec = list(embed(req.text))
        rows = db.fetchall(KNN_SQL, (vec, vec, k))
        if not rows:
            return lexical_classifier(req)

        votes: dict[str, float] = {}
        diffs: dict[str, list[int]] = {}
        for r in rows:
            sim = max(float(r["sim"]), 0.0)
            votes[r["task_type_id"]] = votes.get(r["task_type_id"], 0.0) + sim
            diffs.setdefault(r["task_type_id"], []).append(r["difficulty"])

        total = sum(votes.values()) or 1.0
        task = max(votes, key=votes.__getitem__)
        conf = votes[task] / total
        d = sorted(diffs[task])[len(diffs[task]) // 2]
        return task, conf, int(d)

    return classify

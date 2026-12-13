"""Case-Based Reasoning (CBR) store with 50/50 TF-IDF + meta-feature retrieval and holdout sanitization."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from dsagent.schemas import Case

SEED_CASES_PATH = Path(__file__).resolve().parent / "seed_cases.jsonl"

META_KEYS = (
    "n_rows",
    "n_features",
    "pos_rate",
    "frac_categorical",
    "max_cardinality",
    "missing_frac",
)
META_SCALES = {
    "n_rows": 50000.0,
    "n_features": 30.0,
    "pos_rate": 1.0,
    "frac_categorical": 1.0,
    "max_cardinality": 100.0,
    "missing_frac": 0.5,
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _tfidf_cosine(query_tokens: list[str], docs_tokens: list[list[str]]) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return []
    df: Counter[str] = Counter()
    for toks in docs_tokens:
        for t in set(toks):
            df[t] += 1
    idf = {t: math.log((1 + n_docs) / (1 + c)) + 1.0 for t, c in df.items()}

    def vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        total = max(len(toks), 1)
        return {t: (cnt / total) * idf.get(t, 1.0) for t, cnt in tf.items()}

    q_vec = vec(query_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    scores: list[float] = []
    for toks in docs_tokens:
        d_vec = vec(toks)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
        if q_norm == 0.0 or d_norm == 0.0:
            scores.append(0.0)
            continue
        dot = sum(q_vec.get(t, 0.0) * v for t, v in d_vec.items())
        scores.append(dot / (q_norm * d_norm))
    return scores


def _meta_similarity(q_meta: dict[str, Any], d_meta: dict[str, Any]) -> float:
    if not q_meta or not d_meta:
        return 0.5
    diffs: list[float] = []
    for k in META_KEYS:
        if k in q_meta and k in d_meta:
            scale = META_SCALES[k]
            qv = float(q_meta[k]) / scale
            dv = float(d_meta[k]) / scale
            diffs.append((qv - dv) ** 2)
    if not diffs:
        return 0.5
    dist = math.sqrt(sum(diffs) / len(diffs))
    return 1.0 / (1.0 + dist)


METRIC_TEXT_RE = re.compile(
    r"\b(?:ROC[- ]?AUC|PR[- ]?AUC|F1|Brier|ECE|Log[- ]?Loss)\s*[=:]\s*0?\.\d+",
    re.IGNORECASE,
)


def detect_case_holdout_leak(case: Case) -> list[str]:
    """Detect any unquarantined hold-out metrics in lesson text or non-holdout_* outcome keys on S09+ cases."""
    leaks: list[str] = []
    if case.stage in ("S09_holdout_unseal", "S10_report", "S11_final_audit"):
        if METRIC_TEXT_RE.search(case.lesson):
            leaks.append(f"{case.case_id}:lesson_contains_holdout_metric")
        for k, v in case.outcome.items():
            if (
                not k.startswith("holdout_")
                and k not in {"status", "attempt"}
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            ):
                leaks.append(f"{case.case_id}:unquarantined_outcome_{k}")
    return leaks


def sanitize_case_for_planning(case: Case) -> tuple[Case, list[str]]:
    """Strip any outcome.holdout_* fields and scrub S09+ metric numbers from lesson (G_MEMORY_NO_TEST_LEAK)."""
    removed = [k for k in case.outcome if k.startswith("holdout_")]
    clean_outcome = {k: v for k, v in case.outcome.items() if not k.startswith("holdout_")}
    clean_lesson = case.lesson
    if case.stage in ("S09_holdout_unseal", "S10_report", "S11_final_audit") and METRIC_TEXT_RE.search(clean_lesson):
        clean_lesson = "Hold-out stage executed once under precommitment; numeric metrics quarantined from CBR."
        removed.append("lesson_metric_scrubbed")
    clean = case.model_copy(update={"outcome": clean_outcome, "lesson": clean_lesson})
    return clean, removed


class ExperimentMemory:
    """Persistent JSONL CBR case bank seeded from seed_cases.jsonl."""

    def __init__(self, bank_path: Path, seed_path: Path | None = None) -> None:
        self.bank_path = bank_path
        self.seed_path = seed_path or SEED_CASES_PATH
        self._cases: list[Case] = []
        self._load_or_initialize()

    def _load_or_initialize(self) -> None:
        self.bank_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.bank_path.exists():
            seed_text = self.seed_path.read_text(encoding="utf-8")
            self.bank_path.write_text(seed_text, encoding="utf-8")

        loaded: dict[str, Case] = {}
        # Ensure seed cases always exist
        for line in self.seed_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = Case.model_validate_json(line)
                loaded[c.case_id] = c
        for line in self.bank_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = Case.model_validate_json(line)
                loaded[c.case_id] = c
        self._cases = [loaded[k] for k in sorted(loaded.keys())]

    def all_cases(self) -> list[Case]:
        return list(self._cases)

    def add_case(self, case: Case) -> None:
        existing_ids = {c.case_id for c in self._cases}
        if case.case_id in existing_ids:
            self._cases = [c for c in self._cases if c.case_id != case.case_id]
        self._cases.append(case)
        self._cases.sort(key=lambda c: c.case_id)
        with self.bank_path.open("w", encoding="utf-8") as f:
            for c in self._cases:
                f.write(c.model_dump_json() + "\n")

    def retrieve(
        self,
        *,
        stage: str,
        task_signature: str,
        context: str,
        dataset_meta: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> list[tuple[Case, float]]:
        """Retrieve top_k sanitized cases using 50/50 TF-IDF cosine + meta-feature similarity."""
        if not self._cases:
            return []
        q_tokens = _tokenize(f"{task_signature} {stage} {stage} {context}")
        doc_tokens = [
            _tokenize(f"{c.task_signature} {c.stage} {c.stage} {c.context} {c.lesson}")
            for c in self._cases
        ]
        text_sims = _tfidf_cosine(q_tokens, doc_tokens)
        q_meta = dataset_meta or {}

        scored: list[tuple[float, str, Case, list[str]]] = []
        for c, t_sim in zip(self._cases, text_sims):
            m_sim = _meta_similarity(q_meta, c.dataset_meta)
            stage_bonus = 0.15 if c.stage == stage else 0.0
            score = 0.5 * t_sim + 0.5 * m_sim + stage_bonus
            raw_leaks = detect_case_holdout_leak(c)
            clean_c, _ = sanitize_case_for_planning(c)
            scored.append((round(score, 6), clean_c.case_id, clean_c, raw_leaks))

        # Deterministic sort: descending score, ascending case_id tie-break
        scored.sort(key=lambda item: (-item[0], item[1]))
        self.last_raw_leaks: list[str] = [lk for _, _, _, lks in scored[:top_k] for lk in lks]
        return [(c, sc) for sc, _, c, _ in scored[:top_k]]

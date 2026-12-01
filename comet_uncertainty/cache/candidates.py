"""Look up prompt prototypes and sample candidate answers for verifier scoring.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import hashlib
import json
import os
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

from comet_uncertainty.cache.cambrian import clean_text


_THINK_BLOCK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", flags=re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"<\s*/?\s*think\s*>", flags=re.IGNORECASE)
_THINK_CLOSE_TAG_RE = re.compile(r"<\s*/\s*think\s*>", flags=re.IGNORECASE)


class CandidateBank:
    _NON_GT_SOURCES = ("prototype_positive", "seed_positive")

    def __init__(
        self,
        prototype_bank_jsonl: str,
        assignment_jsonl: str,
        prototype_jsonl: str,
        max_proto_positive_per_t: int,
        seed: int,
    ):
        """Configure candidate limits and load the prototype bank and task assignments."""
        if not prototype_bank_jsonl:
            raise ValueError("task_prior.prototype_bank_jsonl is required.")
        if not os.path.exists(prototype_bank_jsonl):
            raise FileNotFoundError(f"Prototype candidate bank JSONL not found: {prototype_bank_jsonl}")
        self.prototype_bank_jsonl = str(prototype_bank_jsonl)
        self.assignment_jsonl = str(assignment_jsonl or "")
        self.prototype_jsonl = str(prototype_jsonl or "")
        self.max_proto_positive_per_t = int(max_proto_positive_per_t)
        self.seed = int(seed)

        self.prototype_bank_by_pid: Dict[int, Dict] = {}
        self.pid_by_rep_task: Dict[str, int] = {}
        self.pid_by_task: Dict[str, int] = {}
        self.prototype_positives_by_pid: Dict[int, List[Dict]] = {}
        self._load()

    def get_candidates(self, task: str, answer: str, max_candidates: int) -> Tuple[Optional[int], List[Dict]]:
        """Return the prototype ID and a list of candidate records for a task.

        An unmatched task returns (None, []). Candidate records contain the cleaned answer, its
        normalized key, and its source.
        """
        pid = self._lookup_pid(task)
        if pid is None:
            return None, []
        row = self.prototype_bank_by_pid.get(pid)
        if row is None:
            return None, []

        gt_candidate: Optional[Dict] = None
        source_buckets: Dict[str, List[Dict]] = {source: [] for source in self._NON_GT_SOURCES}
        seen = set()

        def add_candidate(text, source: str):
            """Add a cleaned candidate if it passes the sampler's uniqueness checks."""
            nonlocal gt_candidate
            answer_clean = _clean_answer_text(text)
            answer_norm = normalize_key(answer_clean)
            if not answer_norm or answer_norm in seen:
                return
            seen.add(answer_norm)
            cand = {
                "y": answer_clean,
                "y_norm": answer_norm,
                "source": source,
            }
            if source == "sample_gt":
                gt_candidate = cand
            else:
                source_buckets[source].append(cand)

        add_candidate(answer, "sample_gt")

        if self.max_proto_positive_per_t > 0:
            for item in self.prototype_positives_by_pid.get(pid, [])[: self.max_proto_positive_per_t]:
                add_candidate(item.get("y", ""), "prototype_positive")

        for text in row.get("seed_positive_ys", []):
            add_candidate(text, "seed_positive")

        candidates = self._sample_candidates(pid, task, gt_candidate, source_buckets, int(max_candidates))
        return pid, candidates

    def build_sample_key(
        self,
        sample_index: int,
        image_path: str,
        task: str,
        answer: str,
        prototype_id: int,
        candidates: Sequence[Dict],
    ) -> str:
        """Construct the stable identifier used to detect repeated training samples."""
        payload = {
            "sample_index": int(sample_index),
            "image_path": str(image_path or ""),
            "task": normalize_key(task),
            "answer": normalize_key(answer),
            "prototype_id": int(prototype_id),
            "candidates": [
                {
                    "y": str(cand.get("y_norm") or normalize_key(cand.get("y", ""))),
                    "source": str(cand.get("source", "")),
                }
                for cand in candidates
            ],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.md5(raw).hexdigest()

    def _load(self):
        """Index task assignments and prototype answers from the configured files."""
        for row in _read_jsonl(self.prototype_bank_jsonl):
            pid = int(row.get("prototype_id", -1))
            if pid < 0:
                continue
            self.prototype_bank_by_pid[pid] = row
            task_norm = normalize_key(row.get("t", ""))
            if task_norm:
                self.pid_by_rep_task[task_norm] = pid

        if self.assignment_jsonl and os.path.exists(self.assignment_jsonl):
            for row in _read_jsonl(self.assignment_jsonl):
                pid = int(row.get("prototype_id", -1))
                task_norm = normalize_key(row.get("t", ""))
                if pid >= 0 and task_norm:
                    self.pid_by_task[task_norm] = pid

        if self.prototype_jsonl and os.path.exists(self.prototype_jsonl):
            for row in _read_jsonl(self.prototype_jsonl):
                pid = int(row.get("prototype_id", -1))
                if pid < 0:
                    continue
                positives = sorted(
                    list(row.get("positive_ys", [])),
                    key=lambda item: int(item.get("count", 1)),
                    reverse=True,
                )
                self.prototype_positives_by_pid[pid] = positives

    def _lookup_pid(self, task: str) -> Optional[int]:
        """Look up the prototype identifier associated with a normalized task."""
        task_norm = normalize_key(task)
        if task_norm in self.pid_by_task:
            return self.pid_by_task[task_norm]
        if task_norm in self.pid_by_rep_task:
            return self.pid_by_rep_task[task_norm]
        return None

    def _sample_candidates(
        self,
        pid: int,
        task: str,
        gt_candidate: Optional[Dict],
        source_buckets: Dict[str, List[Dict]],
        max_candidates: int,
    ) -> List[Dict]:
        """Draw candidate answers subject to the configured limits and deduplication rules."""
        selected: List[Dict] = []
        if gt_candidate is not None:
            selected.append(gt_candidate)
        if max_candidates > 0 and len(selected) >= max_candidates:
            return selected[:max_candidates]

        rng = self._rng(pid, task)
        buckets = {source: list(source_buckets.get(source, [])) for source in self._NON_GT_SOURCES}
        active = [source for source in self._NON_GT_SOURCES if buckets[source]]
        for source in active:
            rng.shuffle(buckets[source])
        rng.shuffle(active)

        while active:
            next_active: List[str] = []
            for source in active:
                if max_candidates > 0 and len(selected) >= max_candidates:
                    return selected[:max_candidates]
                if not buckets[source]:
                    continue
                selected.append(buckets[source].pop())
                if buckets[source]:
                    next_active.append(source)
            active = next_active
        return selected

    def _rng(self, pid: int, task: str) -> random.Random:
        """Seed the candidate sampler deterministically from the task, prototype, and configured seed."""
        digest = hashlib.md5(f"{self.seed}\t{pid}\t{normalize_key(task)}".encode("utf-8")).hexdigest()
        return random.Random(int(digest[:16], 16))


def normalize_key(value) -> str:
    """Normalize task text for prototype lookups."""
    return clean_text(value)


def _clean_answer_text(value) -> str:
    """Strip reasoning annotations and normalize the remaining answer text."""
    text = "" if value is None else str(value).replace("\r\n", "\n")
    text = _THINK_BLOCK_RE.sub(" ", text)
    close_tags = list(_THINK_CLOSE_TAG_RE.finditer(text))
    if close_tags:
        suffix = text[close_tags[-1].end() :].strip()
        if suffix:
            text = suffix
    text = _THINK_TAG_RE.sub(" ", text)
    return clean_text(text)


def _read_jsonl(path: str) -> List[Dict]:
    """Read the records in a JSON Lines file in order."""
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

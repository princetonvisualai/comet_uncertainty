"""Format benchmark prompts and match generated answers against annotated targets.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ScoringConfig:
    vqa_threshold: float = 0.6
    vqa_match_mode: str = "contains"
    open_match_mode: str = "exact"


def prepare_prompt(row: Dict, benchmark: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Return the question prompt and labeled choices, appending choices when appropriate."""
    question = row.get("question") or row.get("prompt") or row.get("t") or ""
    choices = choice_entries(row.get("choices"))
    if choices and (benchmark in {"mmmu", "mmstar"} or row.get("append_choices", True)):
        return format_mcq_prompt(str(question), choices), choices
    return str(question), choices


def score_answer(
    row: Dict,
    benchmark: str,
    answer: str,
    choices: List[Tuple[str, str]],
    config: ScoringConfig,
):
    """Apply the row's scoring rule and return its mode, correctness label, and scoring details."""
    mode = infer_mode(row, benchmark)
    correct = None
    meta: Dict[str, object] = {}
    if mode == "mcq":
        pred_idx, pred_short = parse_mcq_prediction(answer, choices)
        gt_idx, gt_text = maybe_get_mcq_target(row, choices)
        meta["parsed_choice_idx"] = pred_idx
        meta["parsed_choice_text"] = None if pred_idx is None else choices[pred_idx][1]
        meta["target_choice_idx"] = gt_idx
        meta["target_choice_text"] = gt_text
        if gt_idx is not None:
            correct = int(pred_idx == gt_idx)
        elif gt_text is not None:
            correct = exact_match(pred_short, gt_text)
    elif mode == "vqa":
        acc, match, pred_norm, gts_norm = vqa_accuracy(answer, list(row.get("answers", [])), config.vqa_match_mode)
        meta["vqa_acc"] = float(acc)
        meta["match_count"] = int(match)
        meta["pred_norm"] = pred_norm
        meta["gts_norm"] = gts_norm
        correct = int(acc >= float(config.vqa_threshold))
    elif mode == "contains":
        target = str(row.get("answer") or (row.get("answers") or [""])[0])
        correct = contains_match(answer, target)
        meta["target"] = target
    else:
        target = str(row.get("answer") or (row.get("answers") or [""])[0])
        correct = contains_match(answer, target) if config.open_match_mode == "contains" else exact_match(answer, target)
        meta["target"] = target
    return mode, correct, meta


def row_signature(row: Dict) -> str:
    """Serialize a row with stable key ordering for cache alignment checks."""
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def choice_entries(raw_choices) -> List[Tuple[str, str]]:
    """Turn raw options into ordered pairs of option labels and text."""
    if raw_choices is None:
        return []
    out = []
    for idx, item in enumerate(raw_choices):
        default_label = chr(ord("A") + idx)
        if isinstance(item, dict):
            label = str(item.get("label", default_label)).strip()
            text = str(item.get("text") or item.get("answer") or item.get("choice") or "").strip()
        else:
            label = default_label
            text = str(item).strip()
        out.append((label, text))
    return out


def format_mcq_prompt(question: str, choices: List[Tuple[str, str]]) -> str:
    """Append labeled choices and an answer-letter instruction to the question."""
    lines = [str(question).strip(), "", "Choices:"]
    for label, text in choices:
        lines.append(f"{label}. {text}")
    lines.append("")
    lines.append("Answer with the option letter only.")
    return "\n".join(lines).strip()


def normalize_answer(text: str) -> str:
    """Lowercase answers, remove punctuation and articles, and normalize number words zero through ten."""
    text = str(text or "").lower().strip()
    text = text.replace("\n", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(text.split())
    numbers = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    }
    articles = {"a", "an", "the"}
    words = [numbers.get(w, w) for w in text.split()]
    words = [w for w in words if w not in articles]
    return " ".join(words)


def extract_short_answer(text: str) -> str:
    """Use the first response line and strip common assistant and answer prefixes."""
    text = str(text or "").strip()
    if not text:
        return ""
    line = text.splitlines()[0].strip()
    if line.lower().startswith("assistant:"):
        line = line.split(":", 1)[-1].strip()
    for prefix in ("answer:", "final:", "the answer is"):
        if line.lower().startswith(prefix):
            line = line.split(":", 1)[-1].strip()
    return line


def contains_match(pred: str, target: str) -> int:
    """Check for a containment match after normalizing the response and target."""
    pred_norm = normalize_answer(extract_short_answer(pred))
    target_norm = normalize_answer(target)
    if pred_norm == "" or target_norm == "":
        return 0
    return int(target_norm in pred_norm or pred_norm in target_norm)


def exact_match(pred: str, target: str) -> int:
    """Compare normalized response and target text for equality."""
    return int(normalize_answer(extract_short_answer(pred)) == normalize_answer(target))


def vqa_accuracy(pred: str, answers: List[str], match_mode: str) -> Tuple[float, int, str, List[str]]:
    """Return the capped VQA agreement score, match count, normalized prediction, and references."""
    if not answers:
        return 0.0, 0, "", []
    pred_norm = normalize_answer(extract_short_answer(pred))
    gts = [normalize_answer(answer) for answer in answers]
    if pred_norm == "":
        return 0.0, 0, pred_norm, gts
    if match_mode == "contains":
        def _contains(a: str, b: str) -> bool:
            """Check normalized strings for a match with or without internal spaces."""
            if a == "" or b == "":
                return False
            return f" {a} " in f" {b} " or f" {b} " in f" {a} " or a.replace(" ", "") in b.replace(" ", "") or b.replace(" ", "") in a.replace(" ", "")
        match = sum(1 for gt in gts if _contains(gt, pred_norm) or _contains(pred_norm, gt))
    else:
        match = sum(1 for gt in gts if gt == pred_norm)
    return min(match / 3.0, 1.0), match, pred_norm, gts


def parse_mcq_prediction(pred: str, choices: List[Tuple[str, str]]) -> Tuple[Optional[int], str]:
    """Resolve a predicted letter, number, or option text to a zero-based choice index when possible."""
    short = extract_short_answer(pred)
    if short == "":
        return None, ""
    upper = short.upper().strip()
    match = re.match(r"^([A-Z])(?:[\)\].:\s]|$)", upper)
    if match:
        letter = match.group(1)
        for idx, (label, _) in enumerate(choices):
            if letter == label.upper():
                return idx, short
    num_match = re.match(r"^(\d+)(?:[\)\].:\s]|$)", upper)
    if num_match:
        idx = int(num_match.group(1)) - 1
        if 0 <= idx < len(choices):
            return idx, short
    pred_norm = normalize_answer(short)
    for idx, (_, text) in enumerate(choices):
        text_norm = normalize_answer(text)
        if pred_norm == text_norm or (text_norm and text_norm in pred_norm) or (pred_norm and pred_norm in text_norm):
            return idx, short
    return None, short


def infer_mode(row: Dict, benchmark: str) -> str:
    """Choose the scoring mode from the row's explicit setting, options, benchmark, or targets."""
    if row.get("mode"):
        return str(row["mode"]).lower()
    if row.get("choices"):
        return "mcq"
    if benchmark in {"vizwiz", "vqav2", "okvqa", "textvqa"}:
        return "vqa"
    answers = row.get("answers")
    if isinstance(answers, list) and len(answers) > 1:
        return "vqa"
    if row.get("contains_match"):
        return "contains"
    return "exact"


def maybe_get_mcq_target(row: Dict, choices: List[Tuple[str, str]]) -> Tuple[Optional[int], Optional[str]]:
    """Resolve a multiple-choice annotation to an index and answer text when available."""
    if row.get("answer_idx") is not None:
        idx = int(row["answer_idx"])
        if 0 <= idx < len(choices):
            return idx, choices[idx][1]
    target = row.get("answer")
    if target is None:
        return None, None
    target_norm = normalize_answer(str(target))
    for idx, (label, text) in enumerate(choices):
        if target_norm in {normalize_answer(label), normalize_answer(text)}:
            return idx, text
    return None, str(target)

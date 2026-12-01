"""Build a prompt-prototype bank from observed positive answers in Cambrian conversations.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import logging
import os
import random
from collections import Counter
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from comet_uncertainty.progress import ProgressLogger, RowFileProgressLogger


def run(cfg) -> Dict[str, str]:
    """Collect tasks, cluster prompts, and write the positive-answer bank, reusing intermediate files when enabled."""
    output_dir = str(_get(cfg, "output_dir"))
    os.makedirs(output_dir, exist_ok=True)
    _set_seed(int(_get(cfg, "seed", 0)))
    progress = _as_bool(_get(cfg, "progress", True))
    resume_existing = _as_bool(_get(cfg, "resume_existing", True))

    collect_jsonl = os.path.join(output_dir, "tasks_collected.jsonl")
    prototype_jsonl = os.path.join(output_dir, "tasks_prototypes.jsonl")
    assignment_jsonl = os.path.join(output_dir, "task_to_prototype.jsonl")
    prototype_bank_jsonl = _resolve_prototype_bank_jsonl(cfg, output_dir)
    for output_path in (collect_jsonl, prototype_jsonl, assignment_jsonl, prototype_bank_jsonl):
        _ensure_parent_dir(output_path)

    if resume_existing and os.path.exists(collect_jsonl):
        collected = _read_jsonl(collect_jsonl)
        logging.info("[task-prior:collect] resume existing rows=%d path=%s", len(collected), collect_jsonl)
    else:
        collected = collect_cambrian_tasks(
            jsonl_path=str(_get(cfg, "jsonl_path")),
            output_jsonl=collect_jsonl,
            pick_pair=str(_get(cfg, "pick_pair")),
            max_records=int(_get(cfg, "max_records")),
            max_pos_y_per_t=int(_get(cfg, "max_pos_y_per_t")),
            log_every=int(_get(cfg, "collect_log_every")),
            progress=progress,
        )
    if resume_existing and os.path.exists(prototype_jsonl) and os.path.exists(assignment_jsonl):
        prototypes = _read_jsonl(prototype_jsonl)
        logging.info("[task-prior:cluster] resume existing prototypes=%d path=%s", len(prototypes), prototype_jsonl)
    else:
        prototypes = cluster_tasks(
            collect_jsonl=collect_jsonl,
            prototype_jsonl=prototype_jsonl,
            assignment_jsonl=assignment_jsonl,
            cluster_max_tasks=int(_get(cfg, "cluster_max_tasks")),
            max_pos_y_per_t=int(_get(cfg, "max_pos_y_per_t")),
            sim_model_name=str(_get(cfg, "sim_model_name")),
            sim_threshold=float(_get(cfg, "sim_threshold")),
            sim_batch_size=int(_get(cfg, "sim_batch_size")),
            sim_device=str(_get(cfg, "sim_device")),
            sim_dtype=str(_get(cfg, "sim_dtype")),
            sim_local_files_only=_as_bool(_get(cfg, "sim_local_files_only", True)),
            log_every=int(_get(cfg, "cluster_log_every")),
            progress=progress,
        )
    bank_rows = write_prototype_candidate_bank(
        prototype_jsonl=prototype_jsonl,
        output_jsonl=prototype_bank_jsonl,
        seed_positive_y=int(_get(cfg, "bank_seed_positive_y", 0)),
        min_positive_ys=int(_get(cfg, "bank_min_positive_ys", 0)),
    )
    num_dropped_min_positive = max(0, len(prototypes) - len(bank_rows))
    return {
        "collect_jsonl": collect_jsonl,
        "prototype_jsonl": prototype_jsonl,
        "assignment_jsonl": assignment_jsonl,
        "prototype_bank_jsonl": prototype_bank_jsonl,
        "num_collected_tasks": str(len(collected)),
        "num_prototypes": str(len(prototypes)),
        "num_bank_prototypes": str(len(bank_rows)),
        "num_dropped_min_positive": str(num_dropped_min_positive),
    }


def collect_cambrian_tasks(
    jsonl_path: str,
    output_jsonl: str,
    pick_pair: str,
    max_records: int,
    max_pos_y_per_t: int,
    log_every: int,
    progress: bool,
) -> List[Dict]:
    """Aggregate observed answers by normalized prompt and write the ordered task records."""
    if not jsonl_path:
        raise ValueError("task_prior.jsonl_path is required.")

    task_map: Dict[str, Dict] = {}
    dropped_empty = 0
    total = 0

    file_size = os.path.getsize(jsonl_path)
    progress_log = RowFileProgressLogger(
        stage="task-prior:collect",
        total_bytes=max(1, file_size),
        total_rows=int(max_records),
        enabled=progress and log_every > 0,
    )
    progress_log.start(source=jsonl_path)

    bytes_read = 0
    with open(jsonl_path, "rb") as f:
        for idx, raw_line in enumerate(f):
            if max_records > 0 and idx >= max_records:
                break
            bytes_read += len(raw_line)
            if not raw_line.strip():
                continue
            line = raw_line.decode("utf-8")
            if not line.strip():
                continue
            total += 1
            obj = json.loads(line)
            pairs = _extract_pairs(obj.get("conversations", []))
            t_raw, y_raw = _pick_pair(pairs, pick_pair)
            t_clean = _clean_text(t_raw)
            y_clean = _clean_text(y_raw)
            if not t_clean or not y_clean:
                dropped_empty += 1
                continue

            t_key = _normalize_key(t_clean, lowercase=False)
            y_key = _normalize_key(y_clean, lowercase=False)
            rec = task_map.setdefault(
                t_key,
                {
                    "t_variants": Counter(),
                    "y_counts": Counter(),
                    "y_repr": {},
                    "num_examples": 0,
                },
            )
            rec["num_examples"] += 1
            rec["t_variants"][t_clean] += 1
            rec["y_counts"][y_key] += 1
            if y_key not in rec["y_repr"]:
                rec["y_repr"][y_key] = y_clean

            if log_every > 0 and total % log_every == 0:
                progress_log.update(
                    bytes_read=bytes_read,
                    rows=total,
                    unique_tasks=len(task_map),
                    dropped=dropped_empty,
                )

    rows: List[Dict] = []
    for t_key, rec in task_map.items():
        t_repr = rec["t_variants"].most_common(1)[0][0]
        y_common = rec["y_counts"].most_common(None if max_pos_y_per_t <= 0 else max_pos_y_per_t)
        y_rows = [
            {
                "y": rec["y_repr"].get(y_key, y_key),
                "y_norm": y_key,
                "count": int(cnt),
            }
            for y_key, cnt in y_common
        ]
        rows.append(
            {
                "t": t_repr,
                "t_norm": t_key,
                "num_examples": int(rec["num_examples"]),
                "num_unique_y": int(len(rec["y_counts"])),
                "positive_ys": y_rows,
            }
        )

    rows.sort(key=lambda x: x["num_examples"], reverse=True)
    for i, row in enumerate(rows):
        row["task_id"] = i

    _write_jsonl(output_jsonl, rows)
    meta = {
        "source_jsonl": jsonl_path,
        "pick_pair": pick_pair,
        "max_records": int(max_records),
        "total_records_read": int(total),
        "dropped_empty_pairs": int(dropped_empty),
        "num_unique_tasks": int(len(rows)),
        "lowercase_t": False,
        "lowercase_y": False,
        "max_pos_y_per_t": int(max_pos_y_per_t),
    }
    _write_json(output_jsonl + ".meta.json", meta)
    progress_log.done(
        bytes_read=bytes_read,
        rows=total,
        unique_tasks=len(rows),
        dropped=dropped_empty,
        output=output_jsonl,
    )
    return rows


def cluster_tasks(
    collect_jsonl: str,
    prototype_jsonl: str,
    assignment_jsonl: str,
    cluster_max_tasks: int,
    max_pos_y_per_t: int,
    sim_model_name: str,
    sim_threshold: float,
    sim_batch_size: int,
    sim_device: str,
    sim_dtype: str,
    sim_local_files_only: bool,
    log_every: int,
    progress: bool,
) -> List[Dict]:
    """Greedily cluster embedded prompts by similarity and write prototypes and task assignments."""
    tasks = _read_jsonl(collect_jsonl)
    if len(tasks) == 0:
        raise ValueError(f"No tasks found in {collect_jsonl}")

    if cluster_max_tasks > 0:
        tasks = sorted(tasks, key=lambda x: x.get("num_examples", 0), reverse=True)[:cluster_max_tasks]
        logging.debug("[task-prior:cluster] using top %d tasks by support", len(tasks))

    texts = [row["t"] for row in tasks]
    dtype = _dtype_from_name(sim_dtype)
    embs = _embed_texts(
        texts,
        sim_model_name,
        sim_batch_size,
        sim_device,
        dtype,
        local_files_only=sim_local_files_only,
        progress=progress,
    )
    embs = F.normalize(embs.float(), dim=-1)

    order = sorted(
        range(len(tasks)),
        key=lambda i: (tasks[i].get("num_examples", 0), tasks[i].get("num_unique_y", 0)),
        reverse=True,
    )

    centers = torch.empty((0, embs.size(1)), dtype=torch.float32)
    center_weights: List[float] = []
    prototypes: List[Dict] = []
    assignments = [-1] * len(tasks)

    progress_log = ProgressLogger(
        stage="task-prior:cluster",
        total_units=len(order),
        unit_name="tasks",
        enabled=progress and log_every > 0,
    )
    progress_log.start(threshold=f"{sim_threshold:.3f}")

    for rank, i in enumerate(order):
        e = embs[i]
        w = float(max(1, tasks[i].get("num_examples", 1)))

        if centers.size(0) == 0:
            best_sim = -1.0
            best_idx = -1
        else:
            sims = torch.mv(centers, e)
            sim_val, sim_idx = torch.max(sims, dim=0)
            best_sim = float(sim_val.item())
            best_idx = int(sim_idx.item())

        if best_idx >= 0 and best_sim >= sim_threshold:
            pid = best_idx
            assignments[i] = pid
            proto = prototypes[pid]
            proto["member_task_ids"].append(int(tasks[i]["task_id"]))
            proto["num_member_tasks"] += 1
            proto["total_examples"] += int(tasks[i].get("num_examples", 0))
            _merge_y_counter(proto["_y_counter"], proto["_y_repr"], tasks[i])

            old_w = center_weights[pid]
            new_w = old_w + w
            updated = (centers[pid] * old_w + e * w) / max(new_w, 1e-8)
            centers[pid] = F.normalize(updated.unsqueeze(0), dim=-1).squeeze(0)
            center_weights[pid] = new_w
        else:
            pid = len(prototypes)
            assignments[i] = pid
            y_counter = Counter()
            y_repr: Dict[str, str] = {}
            _merge_y_counter(y_counter, y_repr, tasks[i])
            prototypes.append(
                {
                    "prototype_id": pid,
                    "representative_task_id": int(tasks[i]["task_id"]),
                    "representative_t": tasks[i]["t"],
                    "num_member_tasks": 1,
                    "member_task_ids": [int(tasks[i]["task_id"])],
                    "total_examples": int(tasks[i].get("num_examples", 0)),
                    "_y_counter": y_counter,
                    "_y_repr": y_repr,
                }
            )
            centers = torch.cat([centers, e.unsqueeze(0)], dim=0)
            center_weights.append(w)

        if log_every > 0 and (rank + 1) % log_every == 0:
            progress_log.update(
                current_units=rank + 1,
                prototypes=len(prototypes),
                threshold=f"{sim_threshold:.3f}",
            )

    proto_rows: List[Dict] = []
    for proto in prototypes:
        y_common = proto["_y_counter"].most_common(None if max_pos_y_per_t <= 0 else max_pos_y_per_t)
        y_rows = [
            {
                "y": proto["_y_repr"].get(y_norm, y_norm),
                "y_norm": y_norm,
                "count": int(cnt),
            }
            for y_norm, cnt in y_common
        ]
        proto_rows.append(
            {
                "prototype_id": int(proto["prototype_id"]),
                "representative_task_id": int(proto["representative_task_id"]),
                "t": proto["representative_t"],
                "num_member_tasks": int(proto["num_member_tasks"]),
                "total_examples": int(proto["total_examples"]),
                "member_task_ids": proto["member_task_ids"],
                "num_unique_y": int(len(proto["_y_counter"])),
                "positive_ys": y_rows,
            }
        )

    proto_rows.sort(key=lambda x: x["total_examples"], reverse=True)
    for new_pid, row in enumerate(proto_rows):
        row["prototype_id"] = new_pid

    sorted_old_ids = [p["prototype_id"] for p in sorted(prototypes, key=lambda z: z["total_examples"], reverse=True)]
    oldpid_to_newpid = {old_pid: new_pid for new_pid, old_pid in enumerate(sorted_old_ids)}

    assign_rows: List[Dict] = []
    for i, task in enumerate(tasks):
        old_pid = assignments[i]
        new_pid = oldpid_to_newpid.get(old_pid, old_pid)
        assign_rows.append(
            {
                "task_id": int(task["task_id"]),
                "t": task["t"],
                "prototype_id": int(new_pid),
                "num_examples": int(task.get("num_examples", 0)),
            }
        )

    _write_jsonl(prototype_jsonl, proto_rows)
    _write_jsonl(assignment_jsonl, assign_rows)
    meta = {
        "input_tasks": int(len(tasks)),
        "num_prototypes": int(len(proto_rows)),
        "sim_model_name": sim_model_name,
        "sim_threshold": float(sim_threshold),
        "cluster_max_tasks": int(cluster_max_tasks),
    }
    _write_json(prototype_jsonl + ".meta.json", meta)
    progress_log.done(
        current_units=len(order),
        prototypes=len(proto_rows),
        prototype_jsonl=prototype_jsonl,
        assignment_jsonl=assignment_jsonl,
    )
    return proto_rows


def write_prototype_candidate_bank(
    prototype_jsonl: str,
    output_jsonl: str,
    seed_positive_y: int,
    min_positive_ys: int,
) -> List[Dict]:
    """Filter prototypes by positive-answer support and write the selected seed answers."""
    proto_rows = _read_jsonl(prototype_jsonl)
    out_rows: List[Dict] = []
    dropped_min_positive = 0
    for row in proto_rows:
        positive_ys = list(row.get("positive_ys", []))
        if min_positive_ys > 0 and len(positive_ys) < min_positive_ys:
            dropped_min_positive += 1
            continue
        selected_positive_ys = positive_ys[:seed_positive_y] if seed_positive_y > 0 else positive_ys
        seed_positive_ys = [x.get("y", "") for x in selected_positive_ys if x.get("y", "")]
        out_rows.append(
            {
                "prototype_id": int(row.get("prototype_id", -1)),
                "t": row.get("t", ""),
                "num_member_tasks": int(row.get("num_member_tasks", 1)),
                "total_examples": int(row.get("total_examples", 0)),
                "seed_positive_ys": seed_positive_ys,
            }
        )

    _write_jsonl(output_jsonl, out_rows)
    meta = {
        "prototype_jsonl": prototype_jsonl,
        "output_jsonl": output_jsonl,
        "seed_positive_y": int(seed_positive_y),
        "min_positive_ys": int(min_positive_ys),
        "input_rows": int(len(proto_rows)),
        "kept_rows": int(len(out_rows)),
        "dropped_min_positive": int(dropped_min_positive),
        "mode": "prototype_candidate_bank",
    }
    _write_json(output_jsonl + ".meta.json", meta)
    logging.info(
        "[task-prior:bank] wrote rows=%d input=%d dropped_min_positive=%d min_positive_ys=%d path=%s",
        len(out_rows),
        len(proto_rows),
        dropped_min_positive,
        min_positive_ys,
        output_jsonl,
    )
    return out_rows


@torch.no_grad()
def _embed_texts(
    texts: List[str],
    model_name: str,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    local_files_only: bool,
    progress: bool,
) -> torch.Tensor:
    """Encode batches of prompts and return normalized text embeddings on CPU."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=bool(local_files_only))
    device = _device_or_cpu(device)
    if device == "cpu" and dtype != torch.float32:
        logging.warning("[task-prior:cluster] forcing sim dtype to fp32 on CPU")
        dtype = torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=bool(local_files_only))
    model = model.to(device)
    model.eval()

    batch_starts = list(range(0, len(texts), batch_size))
    log_every = max(1, len(batch_starts) // 20)
    progress_log = ProgressLogger(
        stage="task-prior:embed",
        total_units=len(batch_starts),
        unit_name="batches",
        enabled=progress,
    )
    progress_log.start(model=model_name, texts=len(texts), batch_size=batch_size)

    all_feats = []
    for batch_idx, i in enumerate(batch_starts, start=1):
        chunk = texts[i : i + batch_size]
        toks = tokenizer(chunk, padding=True, truncation=True, return_tensors="pt")
        model_inputs = {
            "input_ids": toks["input_ids"].to(device),
            "attention_mask": toks["attention_mask"].to(device),
        }
        if hasattr(model, "get_text_features"):
            feats = model.get_text_features(**model_inputs)
        else:
            out = model(**model_inputs)
            feats = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0, :]
        all_feats.append(F.normalize(feats.float(), dim=-1).cpu())
        if batch_idx % log_every == 0 or batch_idx == len(batch_starts):
            progress_log.update(
                current_units=batch_idx,
                texts=min(i + batch_size, len(texts)),
            )
    progress_log.done(current_units=len(batch_starts), texts=len(texts))
    return torch.cat(all_feats, dim=0)


def _set_seed(seed: int):
    """Seed the random generators used during task collection and clustering."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dtype_from_name(dtype: str):
    """Map the configured similarity-model precision to a PyTorch dtype."""
    dtype = str(dtype).lower()
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    return torch.float32


def _device_or_cpu(device: str) -> str:
    """Fall back to CPU when the requested CUDA device is unavailable."""
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _read_jsonl(path: str) -> List[Dict]:
    """Read the records in a JSON Lines file in order."""
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str, rows: List[Dict]):
    """Write one JSON object per line in the supplied row order."""
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: Dict):
    """Serialize the supplied object as a JSON document."""
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _ensure_parent_dir(path: str):
    """Create the output file's parent directory when one is specified."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def _clean_text(s: str) -> str:
    """Remove image placeholders and normalize whitespace in conversation text."""
    if s is None:
        return ""
    s = str(s).replace("<image>\n", " ").replace("<image>", " ")
    s = " ".join(s.split())
    return s.strip()


def _normalize_key(s: str, lowercase: bool) -> str:
    """Clean text and optionally lowercase it for task or answer aggregation."""
    s = _clean_text(s)
    return s.lower() if lowercase else s


def _extract_pairs(conversations: List[Dict]) -> List[Tuple[str, str]]:
    """Extract completed human-question and GPT-answer pairs from conversation turns."""
    pairs = []
    prev_h = None
    for turn in conversations:
        role = str(turn.get("from", "")).strip().lower()
        val = _clean_text(turn.get("value", ""))
        if role == "human":
            prev_h = val
        elif role == "gpt" and prev_h is not None:
            pairs.append((prev_h, val))
            prev_h = None
    return pairs


def _pick_pair(pairs: List[Tuple[str, str]], mode: str) -> Tuple[str, str]:
    """Choose the first, last, or a random completed pair from a conversation."""
    if not pairs:
        return "", ""
    if mode == "first":
        return pairs[0]
    if mode == "random":
        return random.choice(pairs)
    if mode != "last":
        raise ValueError(f"Unsupported pick_pair={mode!r}")
    return pairs[-1]


def _merge_y_counter(dst_counter: Counter, dst_repr: Dict[str, str], task_row: Dict):
    """Accumulate positive-answer frequencies and representative text across tasks."""
    for y_item in task_row.get("positive_ys", []):
        y_norm = y_item.get("y_norm", _clean_text(y_item.get("y", "")))
        cnt = int(y_item.get("count", 1))
        dst_counter[y_norm] += cnt
        if y_norm not in dst_repr:
            dst_repr[y_norm] = y_item.get("y", y_norm)


def _get(cfg, key: str, default: Any = None) -> Any:
    """Read a configuration field, returning the supplied default when it is absent."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _resolve_prototype_bank_jsonl(cfg, output_dir: str) -> str:
    """Choose the configured candidate-bank file or its default location under the output directory."""
    raw = str(_get(cfg, "prototype_bank_jsonl", "") or "")
    if not raw:
        return os.path.join(output_dir, "prototype_bank.jsonl")
    if raw == "cambrian_ygen_all/prototype_bank.jsonl" and str(output_dir) != "cambrian_ygen_all":
        return os.path.join(output_dir, "prototype_bank.jsonl")
    return raw


def _as_bool(value: Any) -> bool:
    """Interpret a configuration value as a boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")

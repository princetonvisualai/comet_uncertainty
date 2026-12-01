"""Index Cambrian conversation rows and load image-question-answer samples on demand.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

from PIL import Image


@dataclass
class CambrianSample:
    index: int
    image_path: str
    image: Image.Image
    task: str
    answer: str


class CambrianTriplets:
    def __init__(
        self,
        jsonl_path: str,
        image_root: str,
        pick_pair: str = "last",
    ):
        """Index nonempty JSONL rows and configure image lookup and conversation-pair selection."""
        if not jsonl_path:
            raise ValueError("train_cache.jsonl_path or task_prior.jsonl_path is required.")
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"Cambrian JSONL not found: {jsonl_path}")
        self.jsonl_path = str(jsonl_path)
        self.image_root = str(image_root or "")
        self.pick_pair = str(pick_pair or "last").strip().lower()
        if self.pick_pair not in {"first", "last", "random"}:
            raise ValueError(f"Unsupported pick_pair={pick_pair!r}; expected first|last|random.")
        self._offsets = self._index_offsets()

    def __iter__(self) -> Iterator[CambrianSample]:
        """Yield usable image-question-answer samples in source order."""
        for idx in range(len(self)):
            sample = self.get_sample(idx)
            if sample is not None:
                yield sample

    def __len__(self):
        """Return the number of indexed rows, including rows that may be skipped during loading."""
        return len(self._offsets)

    def iter_limited(
        self,
        max_scan_samples: int,
        seed: int = 0,
        shuffle: bool = True,
        shard_id: int = 0,
        num_shards: int = 1,
    ) -> Iterator[CambrianSample]:
        """Yield usable samples from the scan prefix assigned to this shard after optional seeded shuffling."""
        indices = list(range(len(self)))
        if shuffle:
            random.Random(int(seed)).shuffle(indices)
        if int(max_scan_samples) > 0:
            indices = indices[: int(max_scan_samples)]
        num_shards = max(1, int(num_shards))
        shard_id = int(shard_id)
        if shard_id < 0 or shard_id >= num_shards:
            raise ValueError(f"Invalid shard_id={shard_id}; expected 0 <= shard_id < num_shards={num_shards}")
        if num_shards > 1:
            indices = indices[shard_id::num_shards]
        for idx in indices:
            sample = self.get_sample(idx)
            if sample is None:
                continue
            yield sample

    def get_sample(self, idx: int) -> Optional[CambrianSample]:
        """Load a row's selected conversation pair and RGB image, or return None if unusable."""
        row = self._read_row(idx)
        task, answer = self._select_pair(row.get("conversations", []))
        task = clean_text(task)
        answer = clean_text(answer)
        image_rel = row.get("image") or row.get("image_path") or row.get("image_url")
        if not task or not answer or not image_rel:
            return None
        image_path = self._resolve_image_path(str(image_rel))
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            return None
        return CambrianSample(
            index=idx,
            image_path=image_path,
            image=image,
            task=task,
            answer=answer,
        )

    def _index_offsets(self) -> List[int]:
        """Record byte offsets of nonempty lines for random access."""
        offsets: List[int] = []
        with open(self.jsonl_path, "rb") as f:
            offset = 0
            for line in f:
                if line.strip():
                    offsets.append(offset)
                offset += len(line)
        return offsets

    def _read_row(self, idx: int) -> Dict:
        """Seek to an indexed line and decode its JSON object."""
        with open(self.jsonl_path, "rb") as f:
            f.seek(self._offsets[int(idx)])
            return json.loads(f.readline())

    def _resolve_image_path(self, path: str) -> str:
        """Resolve a relative Cambrian image path under the configured root."""
        if os.path.isabs(path) or not self.image_root:
            return path
        return os.path.join(self.image_root, path)

    def _select_pair(self, conversations: List[Dict]) -> Tuple[str, str]:
        """Choose a completed human/GPT turn pair according to the sampling policy."""
        pairs: List[Tuple[str, str]] = []
        pending_human: Optional[str] = None
        for turn in conversations:
            role = str(turn.get("from", "")).strip().lower()
            value = clean_text(turn.get("value", ""))
            if role == "human":
                pending_human = value
            elif role == "gpt" and pending_human is not None:
                pairs.append((pending_human, value))
                pending_human = None
        if not pairs:
            return "", ""
        if self.pick_pair == "first":
            return pairs[0]
        if self.pick_pair == "random":
            return random.choice(pairs)
        return pairs[-1]


def clean_text(value) -> str:
    """Remove image placeholders and collapse whitespace in conversation text."""
    if value is None:
        return ""
    text = str(value).replace("<image>\n", " ").replace("<image>", " ")
    return " ".join(text.split()).strip()

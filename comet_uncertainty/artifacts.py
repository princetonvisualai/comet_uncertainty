"""Write manifests that describe stage outputs and checkpoint selection.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def write_stage_manifest(
    path: str,
    stage: str,
    selected: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
):
    """Write the stage's selected result, artifacts, and records to JSON and return its path."""
    payload = {
        "stage": str(stage),
        "written_at": datetime.now(timezone.utc).isoformat(),
        "selected": selected or {},
        "artifacts": artifacts or {},
    }
    if records is not None:
        payload["records"] = records
    if extra:
        payload.update(extra)

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path

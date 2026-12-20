"""Simple JSON checkpoint manager — one file per batch, safe under crashes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class CheckpointManager:
    def __init__(self, checkpoint_dir: Path):
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.dir / "state.json"

    def completed_batches(self) -> set[int]:
        if not self.state_file.exists():
            return set()
        data = json.loads(self.state_file.read_text(encoding="utf-8"))
        return set(data.get("completed_batches", []))

    def mark_complete(self, batch_id: int, n_students: int, n_records: int) -> None:
        completed = self.completed_batches()
        completed.add(batch_id)
        state = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "completed_batches": sorted(completed),
            "last_batch": {"batch_id": batch_id, "n_students": n_students, "n_records": n_records},
        }
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)
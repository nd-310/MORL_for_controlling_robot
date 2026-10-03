"""File naming, atomic CSV output and checkpoint persistence."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


CSV_COLUMNS = ("timestep", "objective_1", "objective_2")


def artifact_stem(algo: str, seed: int, env_id: str) -> str:
    """Return the required artifact basename."""

    return f"{algo}_{int(seed)}_{env_id}"


def prepare_output(path: Path, overwrite: bool) -> None:
    """Create a parent directory and enforce explicit overwrite semantics."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists: {path}")
        path.unlink()


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError(f"unexpected CSV schema in {path}")
        return list(reader)


def append_front_csv(path: Path, timestep: int, front: np.ndarray) -> None:
    """Atomically append one complete Pareto front to a minimal CSV."""

    values = np.asarray(front, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("front must have shape (n, 2)")
    if len(values) == 0:
        raise ValueError("cannot write an empty Pareto front")
    if not np.all(np.isfinite(values)):
        raise ValueError("front contains NaN or infinity")

    existing = _read_csv_rows(path)
    existing.extend(
        {
            "timestep": str(int(timestep)),
            "objective_1": repr(float(point[0])),
            "objective_2": repr(float(point[1])),
        }
        for point in values
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_front_csv(path: Path, timestep: int, front: np.ndarray, overwrite: bool) -> None:
    """Create a final-evaluation CSV containing exactly one front."""

    prepare_output(path, overwrite=overwrite)
    append_front_csv(path, timestep=timestep, front=front)


def save_checkpoint(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    """Atomically save a portable PyTorch checkpoint."""

    prepare_output(path, overwrite=overwrite)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a trusted local benchmark checkpoint."""

    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"unsupported checkpoint format: {path}")
    return payload


def cpu_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Copy tensor values to CPU for portable checkpoints."""

    return {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }


def state_dict_fingerprint(state_dict: dict[str, Any], extras: Iterable[Any] = ()) -> str:
    """Return a stable SHA-256 digest for exact policy deduplication."""

    import hashlib

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        digest.update(key.encode("utf-8"))
        if torch.is_tensor(value):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(array.shape).encode("ascii"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(array.tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
    for extra in extras:
        digest.update(repr(extra).encode("utf-8"))
    return digest.hexdigest()


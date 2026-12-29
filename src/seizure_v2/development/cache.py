"""Strict cache checks against independently pinned development metadata."""
import re
from pathlib import Path

import numpy as np

from seizure_v2.common import object_hash, sha256
from seizure_v2.data.channels import CHANNELS
from seizure_v2.data.edf import CACHE_LAYOUT, cache_paths, verified_cache
from seizure_v2.data.splits import SPLITS, individual_id
from seizure_v2.data.windows import FS, PREPROCESSING_VERSION, WINDOW_SAMPLES, seizure_samples


def inventory_size(rows):
    """Aggregate sample counts only. No recording paths are opened."""
    if not rows or any(type(n) is not int or n <= 0 for n in rows):
        raise ValueError("Expected positive sample counts")
    return {"recordings": len(rows), "hours": sum(rows) / FS / 3600,
            "windows": sum(n // WINDOW_SAMPLES for n in rows),
            "array_bytes": sum(rows) * len(CHANNELS) * 2,
            "npy_bytes_estimate": sum(rows) * len(CHANNELS) * 2 + 128 * len(rows)}


def check_cache(root, expected, trusted_hash, *, source=None):
    """Check one approved recording. The trust anchor must come from outside the cache."""
    if object_hash(expected) != trusted_hash:
        raise ValueError("Reference metadata differs")
    case = expected["case_id"]
    rec = expected["recording"]
    if (case not in SPLITS["train"] + SPLITS["validation"]
            or individual_id(case) != expected["individual_id"]
            or not re.fullmatch(re.escape(case + "/" + case) + r"_[\w+.-]+\.edf", rec)):
        raise ValueError("Development identity mismatch")
    meta = expected["metadata"]
    n = meta["n_samples"]
    if (meta["case_id"] != case or meta["recording"] != rec or meta["status"] != "prepared"
            or meta["sampling_rate"] != FS or meta["channels"] != CHANNELS
            or meta["cache_layout"] != CACHE_LAYOUT or meta["preprocessing_version"] != PREPROCESSING_VERSION
            or len(meta["calibration"]) != len(CHANNELS) or n <= 0
            or meta["discarded_tail_samples"] != n % WINDOW_SAMPLES):
        raise ValueError("Unsupported recording metadata")
    seizure_samples(meta["seizures"], n)
    base = Path(root).resolve(strict=True)
    array, descriptor = cache_paths(base, rec)
    for path in (array, descriptor):
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Unsafe or missing cache component")
    if source is not None:
        raw = base / "raw" / rec
        if raw.resolve(strict=True) != raw or Path(source) != raw or sha256(raw) != meta["source_sha256"]:
            raise ValueError("Source identity differs")
    actual = verified_cache(base, rec, meta["source_sha256"], meta["seizures"])
    if actual != meta:
        raise ValueError("Cache differs from approved metadata")
    signal = np.load(array, mmap_mode="r", allow_pickle=False)
    if signal.dtype != np.int16 or signal.shape != (n, len(CHANNELS)) or not signal.flags.c_contiguous:
        raise ValueError("Incompatible cache array")
    return inventory_size([n])


def development_summary(metadata_file, pinned_sha256):
    """Read one explicitly chosen, hash-pinned development index, never its signals."""
    import json

    path = Path(metadata_file)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 2**20:
        raise ValueError("Unsupported index")
    if sha256(path) != pinned_sha256:
        raise ValueError("Unapproved development index")
    records = json.loads(path.read_bytes())
    people = set()
    for name, record in records.items():
        case = record["case_id"]
        if (case not in SPLITS["train"] + SPLITS["validation"] or not name.startswith(case + "/")
                or record["recording"] != name or record["status"] != "prepared"
                or record["sampling_rate"] != FS or record["channels"] != CHANNELS
                or record["preprocessing_version"] != PREPROCESSING_VERSION):
            raise ValueError("Not an approved development inventory")
        people.add(individual_id(case))
    return dict(inventory_size([r["n_samples"] for r in records.values()]), people=len(people))

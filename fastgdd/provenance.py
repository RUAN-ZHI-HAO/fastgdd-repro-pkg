"""Identify training code and settings. Legacy hashes certify file integrity only."""
from pathlib import Path
from hashlib import sha256
import json
import shutil
import time

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def identity(locked):
    files = [HERE / (name + ".py") for name in (
        "runner", "experiment_config", "protocol", "clustering", "downstream",
        "refiner", "fast_teacher", "eval_original", "convergence_check", "provenance")]
    files += sorted((HERE.parent / "upstream").rglob("*.py"))
    code = {p.relative_to(HERE.parent).as_posix(): digest(p) for p in files}
    def fingerprint(value):
        return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {"config_sha256": fingerprint(locked), "code_sha256": fingerprint(code)}


def archive(path):
    if path.is_file():
        folder = path.parent / "archive"
        folder.mkdir(exist_ok=True)
        shutil.copy2(path, folder / f"{time.time_ns()}_{path.name}")


def save_json(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf8")
    archive(path)
    tmp.replace(path)


def marker(path, version):
    return dict(version, log_sha256=digest(path))


def current(path, version):
    ok = path.with_suffix(".ok")
    if not path.is_file() or not ok.is_file():
        return False
    try:
        return json.loads(ok.read_text(encoding="utf8")) == marker(path, version)
    except ValueError:
        return False


def verify_logs(directory, locked):
    paths = sorted(directory.glob("formal_*_*.jsonl"))
    legacy = json.loads((HERE / "legacy_manifest.json").read_text(encoding="utf8"))
    version = identity(locked)
    if (version["config_sha256"] == legacy["config_sha256"] and
            {p.name: digest(p) for p in paths} == legacy["logs"]):
        return "legacy"
    if not paths or not all(current(p, version) for p in paths):
        raise ValueError("Mixed, stale or unverified logs. Restore the matching files or rerun --formal.")
    return "verified"


def promote_pilot(directory, candidate, full):
    """Keep the last successful config if an incomplete or failed pilot is run."""
    metrics = candidate["pilot_summary"]
    teacher = metrics["stage2_teacher_gap_pp"]
    passed = (full and min(teacher["ogbn-arxiv"], teacher["reddit"]) >= -0.5
              and min(metrics["stage1_deltas_pp"].values()) >= -0.8
              and min(metrics["stage2_deltas_vs_caar_pp"].values()) >= -0.8)
    if not passed:
        save_json(directory / "pilot_candidate.json", candidate)
        raise RuntimeError("Pilot incomplete or below validation thresholds. Kept locked.json.")
    save_json(directory / "locked.json", candidate)

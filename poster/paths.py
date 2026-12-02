"""Shared paths and identities for the seed-zero poster experiment."""

import gzip
import hashlib
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE if (PACKAGE / "protocol/suite.json").is_file() else PACKAGE.parent
PROTOCOL = ASSETS / "protocol"
RESULTS = ASSETS / "results"
WORK = Path(os.environ.get("POSTER_WORK", Path.cwd() / "work")).expanduser().resolve()
MODELS = ("flow_jepa", "lewm", "ts", "tdmpc2", "dino")
TRAIN = ("expert", "mixed", "zeros", "holdout")
VALID = tuple("val-" + part for part in TRAIN)


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(condition, task):
    if f"{condition}/{task}" not in read(PROTOCOL / "suite.json")["conditions"]:
        raise ValueError(f"Unknown poster condition {condition}/{task}")


def records(task):
    return read(PROTOCOL / "episodes" / (task + ".json.gz"))


def checkpoint(condition, task, family):
    validate(condition, task)
    return WORK / "checkpoints" / condition / task / (family + ".pt")


def train_view(condition, family):
    return (
        "original"
        if condition == "hidden" and family in ("dino", "ts", "tdmpc2")
        else condition
    )


def episode(view, task, index):
    return WORK / "episodes" / view / task / f"{index:05d}.npy"


def label_file(task, index):
    return WORK / "labels" / task / f"{index:05d}.npz"


def stats(condition, task):
    return read(PROTOCOL / "stats" / condition / (task + ".json"))


def bank(condition, task, split="test"):
    doc = read(PROTOCOL / "banks" / condition / task / (split + ".json"))
    identity = doc["identity"]
    body = {k: v for k, v in doc.items() if k != "identity"}
    checksum = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if len(doc["cases"]) != 60 or checksum != identity:
        raise ValueError("Frozen case bank integrity check failed")
    return doc

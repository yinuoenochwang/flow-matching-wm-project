"""Install one published checkpoint after matching its SHA-256 to the poster table."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from poster.paths import MODELS, checkpoint, digest


def main():
    from poster.models import expected_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition")
    parser.add_argument("task")
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("source", type=Path)
    a = parser.parse_args()
    destination = checkpoint(a.condition, a.task, a.family)
    expected = expected_digest(a.condition, a.task, a.family)
    if destination.exists():
        if digest(destination) != expected:
            parser.error(
                "Destination contains different weights. Choose another POSTER_WORK."
            )
        print(destination)
        return
    if digest(a.source) != expected:
        parser.error("Source does not match the published checkpoint digest")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        candidate = Path(tmp) / "checkpoint.pt"
        shutil.copyfile(a.source, candidate)
        if digest(candidate) != expected:
            raise IOError("Copied checkpoint checksum mismatch")
        os.link(candidate, destination)
    print(destination)


if __name__ == "__main__":
    main()

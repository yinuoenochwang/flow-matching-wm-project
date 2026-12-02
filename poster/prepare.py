"""Prepare lossless episode arrays from the pinned MMBench2 XL files."""

import argparse
import itertools
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from poster.paths import (
    PROTOCOL,
    WORK,
    digest,
    episode,
    label_file,
    read,
    records,
    validate,
)


def atomic_array(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            if path.suffix == ".npy":
                np.save(tmp, arrays["rgb"], allow_pickle=False)
            else:
                np.savez(tmp, **arrays)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def raw_files(task, local):
    from huggingface_hub import hf_hub_download

    spec = read(PROTOCOL / "download" / (task + ".json.gz"))
    paths = {}
    for record in spec["files"]:
        name = record["rfilename"]
        path = (
            local / name
            if local
            else Path(
                hf_hub_download(
                    spec["repo_id"],
                    name,
                    repo_type="dataset",
                    revision=spec["revision"],
                )
            )
        )
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Unexpected file size for {name}")
        if record.get("lfs") and digest(path) != record["lfs"]["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        paths[name] = path
    return paths


def strips(paths):
    for path in paths:
        # The authenticated XL strips can exceed Pillow's general image-size limit.
        # Restore it before yielding frames to callers.
        limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(path) as image:
                width, height = image.size
                if image.mode != "RGB" or height != 224 or width <= 0 or width % 224:
                    raise ValueError(f"Unexpected pixel strip in {path}")
                strip = (
                    np.asarray(image)
                    .reshape(224, width // 224, 224, 3)
                    .transpose(1, 0, 2, 3)
                )
        finally:
            Image.MAX_IMAGE_PIXELS = limit
        yield from strip


def original(task, raw_root=None):
    from poster.storage import load_source

    files = raw_files(task, raw_root)
    for _, group in itertools.groupby(records(task), key=lambda row: row["partition"]):
        rows = list(group)
        label_name = rows[0]["state_action_file"].split("/raw/")[-1]
        labels = load_source(files[label_name])
        stem = label_name.removesuffix(".pt") + "-"
        names = sorted(
            (n for n in files if n.startswith(stem) and n.endswith(".png")),
            key=lambda n: int(Path(n).stem.rsplit("-", 1)[1]),
        )
        frames = strips([files[n] for n in names])
        for row in rows:
            lo, hi, i = row["row_start"], row["row_end"], row["index"]
            # Make frames contiguous before releasing the strip backing arrays.
            pixels = np.stack(list(itertools.islice(frames, hi - lo)))
            obs = labels["obs"][lo:hi].cpu().numpy()
            actions = labels["action"][lo:hi, :2].cpu().numpy()
            if (
                len(pixels) != row["frames"]
                or not np.isnan(actions[0]).all()
                or not np.isfinite(actions[1:]).all()
            ):
                raise ValueError(f"Episode alignment failed for {task} episode {i}")
            atomic_array(episode("original", task, i), rgb=pixels)
            atomic_array(label_file(task, i), obs=obs, action=actions)
        if next(frames, None) is not None:
            raise ValueError("Unconsumed RGB frames in source partition")


def videos():
    import cv2
    import torch
    from torch.nn import functional as F

    manifest = read(PROTOCOL / "video.json")
    for clip in manifest["clips"]:
        dest = WORK / clip["file"]
        if dest.exists() and digest(dest) == clip["sha256"]:
            continue
        with tempfile.TemporaryDirectory() as scratch:
            src = Path(scratch) / "clip.mp4"
            url = (
                "https://raw.githubusercontent.com/nicklashansen/dmcontrol-generalization-benchmark/"
                + manifest["commit"]
                + "/"
                + clip["source"]["path"]
            )
            urllib.request.urlretrieve(url, src)
            if digest(src) != clip["source"]["sha256"]:
                raise ValueError("Video source checksum mismatch")
            handle = cv2.VideoCapture(str(src))
            frames = []
            try:
                while True:
                    ok, bgr = handle.read()
                    if not ok:
                        break
                    t = (
                        torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        .permute(2, 0, 1)
                        .float()[None]
                        / 255
                    )
                    t = F.interpolate(
                        t, size=(224, 224), mode="bilinear", align_corners=False
                    )
                    frames.append((t[0].permute(1, 2, 0) * 255).byte().numpy())
            finally:
                handle.release()
            atomic_array(dest, rgb=np.stack(frames))
            if digest(dest) != clip["sha256"]:
                raise ValueError(
                    f"Decoded video differs from the poster release: {dest}"
                )


def derivative(condition, task):
    from poster.dataset import physical
    from poster.wall import WallRenderer
    from poster.marker import RenderPair

    if condition == "walls":
        assignments = read(PROTOCOL / "walls" / (task + ".json.gz"))
        renderer = WallRenderer(task, WORK)
    else:
        renderer = RenderPair()
    try:
        for row in records(task):
            i = row["index"]
            dest = episode(condition, task, i)
            if dest.exists():
                continue
            raw = np.load(episode("original", task, i), mmap_mode="r")
            with np.load(label_file(task, i)) as labels:
                obs = labels["obs"]
            states = physical(task, obs)
            if condition == "walls":
                renderer.reset(1, states[0])
            else:
                a = np.cumsum(obs[0, :2].astype(float))
                target = (
                    0.12 * np.array([np.cos(a).sum(), np.sin(a).sum()]) + obs[0, 2:4]
                )
                renderer.sim.reset(
                    dict(
                        simulator_seed=0, native_target=target, initial_state=states[0]
                    )
                )
            result = np.empty_like(raw)
            for t, state in enumerate(states):
                if condition == "walls":
                    renderer.env._task.restore(renderer.env._base, state)
                    if np.abs(renderer.env._frame().astype(float) - raw[t]).mean() > 2:
                        raise ValueError(
                            f"Renderer differs from source in episode {i}, frame {t}"
                        )
                    result[t] = renderer.apply(raw[t], assignments[i], t)
                else:
                    renderer.set_state(state)
                    result[t], _, _ = renderer.remove_marker(raw[t])
            atomic_array(dest, rgb=result)
    finally:
        renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["original", "walls", "hidden", "videos"])
    parser.add_argument("task", nargs="?")
    parser.add_argument(
        "--raw-root", type=Path, help="Use an existing revision-pinned download tree"
    )
    args = parser.parse_args()
    if args.stage == "videos":
        videos()
        return
    validate(
        "hidden"
        if args.stage == "original" and args.task == "reacher-hard"
        else args.stage,
        args.task,
    )
    if args.stage == "original":
        original(args.task, args.raw_root)
    else:
        derivative(args.stage, args.task)


if __name__ == "__main__":
    main()

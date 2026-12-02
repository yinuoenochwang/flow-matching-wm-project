"""Arrange the four decoded model forecasts and recorded frames into two PNG panels."""

import argparse
from PIL import Image, ImageDraw, ImageFont
from poster.paths import WORK, bank, checkpoint, digest, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition")
    p.add_argument("task")
    a = p.parse_args()
    validate(a.condition, a.task)
    families = ("flow_jepa", "lewm", "ts", "tdmpc2")
    base = WORK / "evaluation/decode/test" / a.condition / a.task
    folders = {
        f: base / f / digest(checkpoint(a.condition, a.task, f)) for f in families
    }
    labels = ("Flow-JEPA", "LeWM", "TS", "TD-MPC2", "Ground truth")
    dest = WORK / "panels" / a.condition / a.task
    dest.mkdir(parents=True, exist_ok=True)
    for c in [
        c for c in bank(a.condition, a.task)["cases"] if not c["initial_success"]
    ][:2]:
        i = c["index"]
        canvas = Image.new("RGB", (1300, 1040), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=23)
        draw.text(
            (36, 8), f"{a.task} · {a.condition} · case {i}", font=font, fill="black"
        )
        for j, (family, label) in enumerate(
            zip((*families, "ground_truth"), labels, strict=True)
        ):
            x = 110 + j * 235
            draw.text((x, 47), label, font=font, fill="black")
            for k, h in enumerate((0, 5, 10, 15)):
                y = 85 + k * 235
                if j == 0:
                    draw.text(
                        (17, y + 90),
                        "Start" if h == 0 else f"+{h}",
                        font=font,
                        fill="black",
                    )
                folder = (
                    folders["flow_jepa" if family == "ground_truth" else family]
                    / f"case-{i:03d}"
                )
                with Image.open(folder / f"{family}-{h:02d}.png") as tile:
                    canvas.paste(tile, (x, y))
        path = dest / f"case-{i:03d}.png"
        canvas.save(path)
        print(path)


if __name__ == "__main__":
    main()

"""Generate synthetic handwritten forms with known ground truth.

  python src/make_forms.py --split test --count 30
Test forms use only Test glyphs, so none of these characters were seen in training.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_layout as L  # noqa: E402
import train as T  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def blank_page():
    page = np.full((L.H, L.W), 255, np.uint8)
    half = L.MARKER // 2
    for cx, cy in L.MARKER_CENTERS:
        cv2.rectangle(page, (cx - half, cy - half), (cx + half, cy + half), 0, -1)
    cv2.putText(page, "DIGITAL INDIA - HANDWRITTEN FORM DIGITISER (DEMO)", (150, 220),
                FONT, 1.0, 40, 2, cv2.LINE_AA)
    for text, org in (("NAME", (150, 385)), ("DATE  (DD / MM / YYYY)", (150, 635)),
                      ("AMOUNT (digits)", (150, 885))):
        cv2.putText(page, text, org, FONT, 0.8, 60, 2, cv2.LINE_AA)
    for x1, y1, x2, y2 in L.BOXES.values():
        cv2.rectangle(page, (x1, y1), (x2, y2), 40, 3)
    # Printed slash characters between the day, month and year boxes
    for x in (318, 528):  # printed "/" between the date cells
        cv2.putText(page, "/", (x, 735), FONT, 1.8, 60, 3, cv2.LINE_AA)
    return page


# Scale the strip to fit inside its box and paste it with minimum so dark ink overlaps correctly
def paste_strip(page, strip, box, rng):
    x1, y1, x2, y2 = box
    avail_w, avail_h = (x2 - x1) - 24, (y2 - y1) - 24
    h, w = strip.shape
    scale = min(avail_w / w, avail_h / h, 3.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(strip, (nw, nh), interpolation=cv2.INTER_CUBIC)
    px = x1 + 12 + rng.randint(0, max(0, avail_w - nw) // 2)
    py = y1 + 12 + (avail_h - nh) // 2 + rng.randint(-3, 3)
    region = page[py:py + nh, px:px + nw]
    np.minimum(region, resized, out=region)


# Simulates a phone photo: perspective warp, a shadow gradient, blur and sensor noise
def camera(page, rng):
    """Simulate a phone photo: perspective, uneven lighting, blur, noise."""
    h, w = page.shape
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])

    def j():
        return rng.randint(15, 70)

    dst = np.float32([[j(), j()], [w - j(), j()], [j(), h - j()], [w - j(), h - j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(page, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderValue=rng.randint(110, 180))
    X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    ang = rng.uniform(0, 2 * math.pi)
    t = (X - 0.5) * math.cos(ang) + (Y - 0.5) * math.sin(ang)
    t = (t - t.min()) / (t.max() - t.min())
    out = out.astype(np.float32) * (1.0 - rng.uniform(0.05, 0.28) * t)
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    noise = np.random.RandomState(rng.randrange(2 ** 31)).normal(0, rng.uniform(0, 5), out.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def make_one(rng, chars_pool, n_chars, digits_pool):
    page = blank_page()
    name_idx = T.random_label(rng, "name", n_chars)
    amount_idx = T.random_label(rng, "amount", 10)
    dd, mm, yyyy = f"{rng.randint(1, 28):02d}", f"{rng.randint(1, 12):02d}", f"{rng.randint(1950, 2035):04d}"
    paste_strip(page, T.render_strip(rng, chars_pool, name_idx), L.BOXES["name"], rng)
    for key, text in (("date_dd", dd), ("date_mm", mm), ("date_yyyy", yyyy)):
        paste_strip(page, T.render_strip(rng, digits_pool, [int(c) for c in text]), L.BOXES[key], rng)
    paste_strip(page, T.render_strip(rng, digits_pool, amount_idx), L.BOXES["amount"], rng)
    # Keep the true answers so the evaluation can compare them with the predictions
    truth = {"name_idx": name_idx, "date": f"{dd}/{mm}/{yyyy}",
             "amount": "".join(str(d) for d in amount_idx)}
    return camera(page, rng), truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--data-root", default=T.DEFAULT_DATA_ROOT)
    a = p.parse_args()

    chars, char_pools = T.build_pools(a.data_root, "chars")
    digits, digit_pools = T.build_pools(a.data_root, "digits")
    out_dir = PROJECT / "data" / "forms_v2" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed + {"train": 0, "val": 1, "test": 2}[a.split])

    truths = []
    for i in range(a.count):
        img, t = make_one(rng, char_pools[a.split], len(chars), digit_pools[a.split])
        name = f"form_{i:03d}.png"
        cv2.imwrite(str(out_dir / name), img)
        truths.append({
            "filename": name,
            "name_text": "".join(L.class_to_char(chars[c]) for c in t["name_idx"]),
            "name_classes": [chars[c] for c in t["name_idx"]],
            "date": t["date"],
            "amount": t["amount"],
        })
    (out_dir / "ground_truth.json").write_text(
        json.dumps(truths, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {a.count} forms to {out_dir}")
    print(json.dumps(truths[0], ensure_ascii=False))


if __name__ == "__main__":
    main()

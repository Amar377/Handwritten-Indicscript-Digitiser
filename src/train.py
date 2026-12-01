"""Crash-safe CRNN-CTC trainer (synthetic strips generated on the fly from DHCD glyphs).

  python src/train.py --field date
  python src/train.py --field amount
  python src/train.py --field name
Run the same command again to resume. Add --test-only to measure accuracy on held-out Test glyphs.
"""
import argparse
import csv
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import CRNN  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = "/content/data/raw/DevanagariHandwrittenCharacterDataset"
IMG_H = 32
SEED = 42
FIELDS = {
    "date": {"kind": "digits", "max_epochs": 40},
    "amount": {"kind": "digits", "max_epochs": 40},
    "name": {"kind": "chars", "max_epochs": 60},
}


# ----------------------------------------------------------------------------- data
def list_classes(split_dir, kind):
    prefix = "digit_" if kind == "digits" else "character_"
    names = [d.name for d in split_dir.iterdir() if d.is_dir() and d.name.startswith(prefix)]
    names.sort(key=lambda n: int(n.split("_")[1]))
    return names


# DHCD glyphs are white ink on black; load_glyph crops tightly around the ink and flips it to dark ink on white
def load_glyph(path):
    """DHCD images are white ink on black. Tight-crop, then return dark ink on white."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    # Pixels above 40 count as ink; their bounding box gives the tight crop
    ys, xs = np.where(img > 40)
    if len(ys) == 0:
        return None
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return 255 - img


def build_pools(data_root, kind):
    data_root = Path(data_root)
    train_dir, test_dir = data_root / "Train", data_root / "Test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Train/Test folders not found under {data_root}. Run the SESSION START cell.")
    classes = list_classes(train_dir, kind)
    if kind == "digits" and len(classes) != 10:
        raise ValueError(f"Expected 10 digit classes, found {len(classes)}")
    if kind == "chars" and len(classes) != 36:
        raise ValueError(f"Expected 36 character classes, found {len(classes)}")
    rng = random.Random(SEED)
    pools = {"train": [], "val": [], "test": []}
    for cname in classes:
        files = sorted((train_dir / cname).glob("*.png"))
        rng.shuffle(files)
        cut = max(1, int(len(files) * 0.85))  # glyphs used for validation strips are never used for training strips
        for split, subset in (("train", files[:cut]), ("val", files[cut:]),
                              ("test", sorted((test_dir / cname).glob("*.png")))):
            glyphs = [g for g in (load_glyph(f) for f in subset) if g is not None]
            if not glyphs:
                raise ValueError(f"No glyphs for class {cname} in split {split}")
            pools[split].append(glyphs)
    return classes, pools


def augment_glyph(rng, g):
    h_target = rng.randint(22, 30)
    w = max(8, int(round(g.shape[1] * h_target / g.shape[0])))
    g = cv2.resize(g, (w, h_target), interpolation=cv2.INTER_AREA)
    # Randomly thicken (erode) or thin (dilate) the strokes to imitate different pens
    r = rng.random()
    k = np.ones((2, 2), np.uint8)
    if r < 0.25:
        g = cv2.erode(g, k)    # thicker ink
    elif r < 0.45:
        g = cv2.dilate(g, k)   # thinner ink
    ang = rng.uniform(-8, 8)
    m = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), ang, 1.0)
    g = cv2.warpAffine(g, m, (g.shape[1], g.shape[0]), borderValue=255)
    if g.shape[1] < 12:
        pad = 12 - g.shape[1]
        left = pad // 2
        g = cv2.copyMakeBorder(g, 0, 0, left, pad - left, cv2.BORDER_CONSTANT, value=255)
    return g


# Paste glyphs left to right with random gaps; np.minimum keeps overlapping ink dark
def render_strip(rng, pool, label):
    # Each glyph is augmented on its own, then the glyphs are joined into one strip
    parts = [augment_glyph(rng, rng.choice(pool[ci])) for ci in label]
    gaps = [rng.randint(2, 9) for _ in parts]
    left, right = rng.randint(4, 12), rng.randint(4, 12)
    total_w = left + sum(p.shape[1] for p in parts) + sum(gaps) + right
    canvas = np.full((IMG_H, total_w), 255, np.uint8)
    x = left
    for p, gap in zip(parts, gaps):
        h, w = p.shape
        y = max(0, min(IMG_H - h, (IMG_H - h) // 2 + rng.randint(-2, 2)))
        region = canvas[y:y + h, x:x + w]
        np.minimum(region, p, out=region)
        x += w + gap
    return canvas


def degrade(rng, img):
    if rng.random() < 0.4:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    out = img.astype(np.float32)
    out = 255 - (255 - out) * rng.uniform(0.75, 1.0)
    # Lower the paper brightness a little to imitate camera and scanner contrast loss
    out = out - rng.uniform(0, 25)
    sigma = rng.uniform(0, 8)
    if sigma > 0.5:
        out = out + np.random.RandomState(rng.randrange(2 ** 31)).normal(0, sigma, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def random_label(rng, field, n_classes):
    if field == "name":
        return [rng.randrange(n_classes) for _ in range(rng.randint(2, 8))]
    if field == "amount":
        n = rng.randint(1, 7)
        digits = [rng.randrange(10) for _ in range(n)]
        if n > 1 and digits[0] == 0:
            digits[0] = rng.randint(1, 9)
        return digits
    s = f"{rng.randint(1, 28):02d}{rng.randint(1, 12):02d}{rng.randint(1950, 2035):04d}"  # DDMMYYYY
    return [int(c) for c in s]


class StripDataset(Dataset):
    def __init__(self, field, pool, n_classes, size, seed):
        self.field, self.pool, self.n_classes = field, pool, n_classes
        self.size, self.seed, self.epoch = size, seed, 0

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + i)
        label = random_label(rng, self.field, self.n_classes)
        img = degrade(rng, render_strip(rng, self.pool, label))
        x = torch.from_numpy(img).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0)
        y = torch.tensor([c + 1 for c in label], dtype=torch.long)  # 0 is reserved for the CTC blank
        return x, y


# Pad every strip to the widest one in the batch with white so they stack into one tensor
def collate(batch):
    xs, ys = zip(*batch)
    max_w = ((max(x.shape[2] for x in xs) + 3) // 4) * 4
    padded = torch.ones(len(xs), 1, IMG_H, max_w)
    for i, x in enumerate(xs):
        padded[i, :, :, :x.shape[2]] = x
    # The CNN divides the width by 4, so the CTC input length is W/4
    in_lens = torch.tensor([x.shape[2] // 4 for x in xs], dtype=torch.long)
    tg_lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    if not bool(torch.all(in_lens >= tg_lens)):
        raise ValueError("Some strips are too narrow for their labels (CTC needs T >= label length)")
    return padded, torch.cat(ys), in_lens, tg_lens


# ----------------------------------------------------------------------------- metrics
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# CTC greedy decoding: take the best class per time step, merge repeats, drop blanks (index 0)
def greedy_decode(out, in_lens):
    idx = out.argmax(2).transpose(0, 1).cpu().tolist()
    decoded = []
    for seq, n in zip(idx, in_lens.tolist()):
        prev, s = 0, []
        for t in seq[:n]:
            if t != prev and t != 0:
                s.append(t)
            prev = t
        decoded.append(s)
    return decoded


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, batches, edits, chars, exact, total = 0.0, 0, 0, 0, 0, 0
    for x, y, in_l, tg_l in loader:
        out = model(x.to(device))
        loss = criterion(out.log_softmax(2), y.to(device), in_l, tg_l)
        loss_sum += float(loss)
        batches += 1
        preds = greedy_decode(out, in_l)
        pos = 0
        for i, length in enumerate(tg_l.tolist()):
            target = y[pos:pos + length].tolist()
            pos += length
            d = edit_distance(preds[i], target)
            edits, chars, total, exact = edits + d, chars + length, total + 1, exact + int(d == 0)
    return {"loss": loss_sum / max(batches, 1), "cer": edits / max(chars, 1), "exact": exact / max(total, 1)}


# ----------------------------------------------------------------------------- checkpoints
# Write to a .tmp file and then rename it, so a crash never leaves a broken checkpoint
def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def backup_old(ckpt_dir):
    old = [p for p in ckpt_dir.glob("*") if p.is_file()]
    if not old:
        return
    dest = ckpt_dir / ("old_" + time.strftime("%Y%m%d_%H%M%S"))
    dest.mkdir(exist_ok=True)
    for p in old:
        os.replace(p, dest / p.name)
    print(f"--fresh: moved previous files to {dest}")


def append_log(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt


# ----------------------------------------------------------------------------- modes
def run_train(args):
    field = args.field
    cfg = FIELDS[field]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = args.max_epochs or cfg["max_epochs"]
    ckpt_dir = PROJECT / "models" / "checkpoints" / (field + (("_" + args.tag) if args.tag else ""))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path, log_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt", ckpt_dir / f"{field}_log.csv"
    if args.fresh:
        backup_old(ckpt_dir)

    classes, pools = build_pools(args.data_root, cfg["kind"])
    n_classes = len(classes)
    train_ds = StripDataset(field, pools["train"], n_classes, args.train_size, seed=1)
    val_ds = StripDataset(field, pools["val"], n_classes, args.val_size, seed=2)
    val_loader = DataLoader(val_ds, batch_size=100, shuffle=False, collate_fn=collate, num_workers=0)

    torch.manual_seed(SEED)
    model = CRNN(n_classes + 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    state = {"epoch": 0, "step": 0, "best_cer": float("inf"), "patience_counter": 0,
             "epoch_loss_sum": 0.0, "done": False}

    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["classes"] != classes:
            raise SystemExit("Checkpoint classes differ from the dataset. Use --fresh to start over.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        # Restore epoch, step and best CER so an interrupted run continues where it stopped
        state.update(ck["state"])
        try:
            torch.set_rng_state(ck["torch_rng"].cpu())
            if ck.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        except Exception as e:  # RNG restore is best-effort
            print("RNG state not restored:", e)
        print(f"RESUMING {field}: epoch {state['epoch'] + 1}, step {state['step']}, best val CER {state['best_cer']:.4f}")
        if state["done"]:
            print(f"{field} already finished ({state['epoch']} epochs). Use --fresh to retrain from scratch.")
            return
    else:
        print(f"Starting {field} from scratch")

    print(f"device={device} classes={n_classes} max_epochs={max_epochs} train_size={args.train_size} "
          f"val_size={args.val_size} batch={args.batch_size} ckpt_dir={ckpt_dir}")

    def make_ckpt():
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "state": dict(state), "classes": classes,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    run_steps = 0
    try:
        while state["epoch"] < max_epochs and not state["done"]:
            epoch = state["epoch"]
            t0 = time.time()
            # Changes the random strips each epoch while keeping them reproducible
            train_ds.epoch = epoch
            order = random.Random(SEED + epoch).sample(range(len(train_ds)), len(train_ds))
            batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
            start = state["step"]
            loader = DataLoader(train_ds, batch_sampler=batches[start:], collate_fn=collate,
                                num_workers=args.workers)
            model.train()
            for k, (x, y, in_l, tg_l) in enumerate(loader, start=start):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                # CTC loss expects log-probabilities shaped [time, batch, classes]
                loss = criterion(model(x).log_softmax(2), y, in_l, tg_l)
                # Skip the update when the loss is inf or nan (CTC can produce this for impossible alignments)
                if torch.isfinite(loss):
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    state["epoch_loss_sum"] += float(loss)
                state["step"] = k + 1
                run_steps += 1
                if state["step"] % args.save_every == 0:
                    save_atomic(make_ckpt(), last_path)
                if args.crash_after_steps and run_steps >= args.crash_after_steps:
                    raise KeyboardInterrupt

            train_loss = state["epoch_loss_sum"] / max(len(batches), 1)
            val = evaluate(model, val_loader, criterion, device)
            scheduler.step(val["cer"])
            improved = val["cer"] < state["best_cer"] - 1e-6
            if improved:
                state["best_cer"], state["patience_counter"] = val["cer"], 0
            else:
                state["patience_counter"] += 1
            state["epoch"] += 1
            state["step"] = 0
            state["epoch_loss_sum"] = 0.0
            stop_reason = ""
            if state["patience_counter"] >= args.patience:
                state["done"], stop_reason = True, f"early stopping (no CER improvement for {args.patience} epochs)"
            elif state["epoch"] >= max_epochs:
                state["done"], stop_reason = True, "reached max epochs"
            ck = make_ckpt()
            save_atomic(ck, last_path)
            if improved:
                save_atomic(ck, best_path)
            lr = optimizer.param_groups[0]["lr"]
            append_log(log_path, {"epoch": state["epoch"], "train_loss": round(train_loss, 4),
                                  "val_loss": round(val["loss"], 4), "val_cer": round(val["cer"], 4),
                                  "val_exact": round(val["exact"], 4), "lr": lr,
                                  "seconds": round(time.time() - t0, 1)})
            print(f"Epoch {state['epoch']}/{max_epochs} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
                  f"val CER {val['cer']:.4f} | val exact {val['exact']:.4f} | lr {lr:.2e} | "
                  f"{time.time() - t0:.0f}s{' | NEW BEST' if improved else ''}")
            if stop_reason:
                print(f"Stopped: {stop_reason}. Epochs used: {state['epoch']}. Best val CER: {state['best_cer']:.4f}")
    except KeyboardInterrupt:
        save_atomic(make_ckpt(), last_path)
        print(f"\nInterrupted. Saved at epoch {state['epoch'] + 1}, step {state['step']}. "
              f"Run the same command again to resume.")
        sys.exit(130)


def run_test(args):
    field = args.field
    cfg = FIELDS[field]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = PROJECT / "models" / "checkpoints" / (field + (("_" + args.tag) if args.tag else ""))
    best_path = ckpt_dir / "best.pt"
    if not best_path.exists():
        raise SystemExit(f"No best.pt in {ckpt_dir}. Train first.")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    classes, pools = build_pools(args.data_root, cfg["kind"])
    if ck["classes"] != classes:
        raise SystemExit("Checkpoint classes differ from the dataset.")
    model = CRNN(len(classes) + 1).to(device)
    model.load_state_dict(ck["model"])
    test_ds = StripDataset(field, pools["test"], len(classes), args.test_size, seed=3)
    loader = DataLoader(test_ds, batch_size=100, shuffle=False, collate_fn=collate, num_workers=0)
    res = evaluate(model, loader, nn.CTCLoss(blank=0, zero_infinity=True), device)
    res.update({"field": field, "test_strips": args.test_size, "epochs_trained": ck["state"]["epoch"]})
    print(json.dumps(res, indent=2))
    out_dir = PROJECT / "outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"test_metrics_{field}.json", "w") as f:
        json.dump(res, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True, choices=list(FIELDS))
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--val-size", type=int, default=600)
    p.add_argument("--test-size", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--tag", default="")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--test-only", action="store_true")
    p.add_argument("--crash-after-steps", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _on_sigterm)
    a = parse_args()
    run_test(a) if a.test_only else run_train(a)

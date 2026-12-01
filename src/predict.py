"""Form digitiser inference.

  python src/predict.py --image "data/forms_v2/test/form_000.png" --out outputs/result
Writes result.json, result.csv, result.html (each crop with the recognised text below it) and crops/*.png
"""
import argparse
import base64
import csv
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_layout as L  # noqa: E402
import form_segment as S  # noqa: E402
from models import CRNN  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
IMG_H = 32
INK_FILL = 28.0 / 32.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = {"name": "Name", "date_dd": "Date: day", "date_mm": "Date: month",
          "date_yyyy": "Date: year", "amount": "Amount"}


def load_models():
    """name -> CRNN over 36 consonants; digits -> CRNN over 10 digits (used for date cells and amount)."""
    models = {}
    for kind, ckpt_name in (("name", "name"), ("digits", "amount")):
        path = PROJECT / "models" / "checkpoints" / ckpt_name / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {path}. Train the {ckpt_name} model first.")
        ck = torch.load(path, map_location=DEVICE, weights_only=False)
        model = CRNN(len(ck["classes"]) + 1).to(DEVICE)
        model.load_state_dict(ck["model"])
        model.eval()
        models[kind] = (model, ck["classes"])
    return models


# Make the crop look like the training strips: dark ink on white, ink about 28 of 32 px tall
def normalise_crop(crop):
    """Make a field crop look like the training strips: dark ink on white, ink about 28/32 of the height."""
    if crop.min() > 140:
        return None  # no ink at all
    # Otsu picks the ink/paper threshold automatically for each crop
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    # Ignore tiny specks; label 0 is the background
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 15]
    if not keep:
        return None
    x1 = min(stats[i, cv2.CC_STAT_LEFT] for i in keep)
    y1 = min(stats[i, cv2.CC_STAT_TOP] for i in keep)
    x2 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep)
    y2 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep)
    ink_h = y2 - y1
    pad_v = int(round(ink_h * (1.0 / INK_FILL - 1.0) / 2))
    pad_h = max(6, int(round(0.25 * ink_h)))
    m = max(pad_v, pad_h) + 2
    padded = cv2.copyMakeBorder(crop, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    region = padded[y1 + m - pad_v:y2 + m + pad_v, x1 + m - pad_h:x2 + m + pad_h]
    h, w = region.shape
    new_w = max(16, int(round(w * IMG_H / h)))
    new_w = ((new_w + 3) // 4) * 4
    interp = cv2.INTER_AREA if h > IMG_H else cv2.INTER_CUBIC
    return cv2.resize(region, (new_w, IMG_H), interpolation=interp)


@torch.no_grad()
def read_crop(model_and_classes, crop):
    """Returns (list of class names, mean per-character probability). Confidence is not calibrated."""
    model, classes = model_and_classes
    img = normalise_crop(crop)
    if img is None:
        return [], 0.0
    x = torch.from_numpy(img).float().div(255.0).sub(0.5).div(0.5)[None, None].to(DEVICE)
    # Per-time-step class probabilities; the best probability is used as a rough confidence
    probs = model(x).softmax(2)[:, 0, :].cpu()
    top_p, top_k = probs.max(1)
    chars, confs, prev = [], [], 0
    for p, k in zip(top_p.tolist(), top_k.tolist()):
        # CTC greedy decode: skip blanks and repeated classes
        if k != prev and k != 0:
            chars.append(classes[k - 1])
            confs.append(p)
        prev = k
    return chars, (sum(confs) / len(confs) if confs else 0.0)


# A date only counts as valid if the calendar accepts it (31/02 is rejected)
def valid_date(dd, mm, yyyy):
    if not (len(dd) == 2 and len(mm) == 2 and len(yyyy) == 4):
        return False
    try:
        datetime(int(yyyy), int(mm), int(dd))
    except ValueError:
        return False
    return 1900 <= int(yyyy) <= 2100


def predict_form(image, models=None, out_dir=None):
    seg = S.segment_fields(image)
    if "error" in seg:
        return {"error": seg["error"]}
    models = models or load_models()
    fields = {}
    for key, info in seg["fields"].items():
        kind = "name" if key == "name" else "digits"
        classes, conf = read_crop(models[kind], info["crop"])
        fields[key] = {"text": "".join(L.class_to_char(c) for c in classes), "classes": classes,
                       "confidence": round(conf, 4), "segmentation": info["how"], "crop": info["crop"]}
    dd, mm, yyyy = (fields[k]["text"] for k in ("date_dd", "date_mm", "date_yyyy"))
    result = {"image": str(image), "name": fields["name"]["text"], "date": f"{dd}/{mm}/{yyyy}",
              "date_valid": valid_date(dd, mm, yyyy), "amount": fields["amount"]["text"], "fields": fields}
    if out_dir:
        save_outputs(result, out_dir)
    return result


def save_outputs(result, out_dir):
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    clean, b64s = {}, {}
    for key, f in result["fields"].items():
        rel = f"crops/{key}.png"
        cv2.imwrite(str(out_dir / rel), f["crop"])
        ok, buf = cv2.imencode(".png", f["crop"])
        b64s[key] = base64.b64encode(buf.tobytes()).decode()
        clean[key] = {k: v for k, v in f.items() if k != "crop"}
        clean[key]["crop_file"] = rel
    payload = {"image": result["image"], "name": result["name"], "date": result["date"],
               "date_valid": result["date_valid"], "amount": result["amount"], "fields": clean}
    (out_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "result.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "name", "date", "date_valid", "amount", "name_conf", "date_conf_min", "amount_conf"])
        date_conf = min(clean[k]["confidence"] for k in ("date_dd", "date_mm", "date_yyyy"))
        w.writerow([result["image"], result["name"], result["date"], result["date_valid"], result["amount"],
                    clean["name"]["confidence"], date_conf, clean["amount"]["confidence"]])
    esc = html.escape
    css = ('body{font-family:"Noto Sans Devanagari","Nirmala UI","Mangal",Arial,sans-serif;margin:16px;}'
           '.card{border:1px solid #bbb;border-radius:8px;padding:10px;margin:10px 12px 10px 0;'
           'display:inline-block;vertical-align:top;}'
           '.label{font-weight:bold;margin-bottom:6px;}'
           '.crop{background:#fff;border:1px solid #ddd;max-width:420px;display:block;}'
           '.text{font-size:30px;margin-top:8px;color:#0a3d91;}'
           '.meta{font-size:12px;color:#555;margin-top:4px;}')
    page = ['<html><head><meta charset="utf-8"><style>' + css + '</style></head><body>',
            '<h3>Recognised form</h3>',
            '<div>Name: <b>%s</b><br>Date: <b>%s</b> (%s)<br>Amount: <b>%s</b></div>' % (
                esc(result["name"]), esc(result["date"]),
                "valid date" if result["date_valid"] else "NOT a valid date", esc(result["amount"]))]
    for key, f in result["fields"].items():
        shown = esc(f["text"]) if f["text"] else "(nothing read)"
        page.append('<div class="card"><div class="label">%s</div><img class="crop" src="data:image/png;base64,%s">'
                    '<div class="text">%s</div><div class="meta">confidence %.2f | box: %s</div></div>'
                    % (LABELS[key], b64s[key], shown, f["confidence"], f["segmentation"]))
    page.append("</body></html>")
    (out_dir / "result.html").write_text("\n".join(page), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs/result")
    a = p.parse_args()
    res = predict_form(a.image, out_dir=a.out)
    if "error" in res:
        raise SystemExit("Could not process the form: " + res["error"])
    print(json.dumps({k: res[k] for k in ("name", "date", "date_valid", "amount")}, ensure_ascii=False, indent=2))
    print("Saved to", a.out)


if __name__ == "__main__":
    main()

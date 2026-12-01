"""Field-level accuracy on generated forms with known ground truth.

  python src/evaluate_forms.py --split test
Writes outputs/accuracy_report.md, outputs/field_accuracy.csv and outputs/form_predictions.csv
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_layout as L  # noqa: E402
import predict as P  # noqa: E402
from train import edit_distance  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    forms_dir = PROJECT / "data" / "forms_v2" / a.split
    truth = json.loads((forms_dir / "ground_truth.json").read_text(encoding="utf-8"))
    models = P.load_models()

    stats = {k: {"n": 0, "exact": 0, "edits": 0, "chars": 0} for k in ("name", "date", "amount")}
    seg = collections.Counter()
    failed, rows, date_valid = [], [], 0

    # Edit distance gives partial credit for almost-correct reads; CER = edits / reference length
    def add(field, ref, pred):
        s = stats[field]
        d = edit_distance(list(pred), list(ref))
        s["n"] += 1
        s["exact"] += int(d == 0)
        s["edits"] += d
        s["chars"] += len(ref)
        return d == 0

    for t in truth:
        ref_name, ref_date, ref_amt = t["name_classes"], t["date"].replace("/", ""), t["amount"]
        res = P.predict_form(forms_dir / t["filename"], models=models)
        if "error" in res:
            failed.append((t["filename"], res["error"]))
            add("name", ref_name, [])
            add("date", ref_date, "")
            add("amount", ref_amt, "")
            rows.append([t["filename"], t["name_text"], "", False, t["date"], "", False, False, t["amount"], "", False])
            continue
        seg["rectified"] += 1
        for key, f in res["fields"].items():
            seg[(key, f["segmentation"])] += 1
        f = res["fields"]
        pred_date = "".join(f[k]["text"] for k in ("date_dd", "date_mm", "date_yyyy"))
        ok_name = add("name", ref_name, f["name"]["classes"])
        ok_date = add("date", ref_date, pred_date)
        ok_amt = add("amount", ref_amt, f["amount"]["text"])
        date_valid += int(res["date_valid"])
        rows.append([t["filename"], t["name_text"], res["name"], ok_name, t["date"], res["date"], res["date_valid"],
                     ok_date, t["amount"], res["amount"], ok_amt])

    n = len(truth)
    lines = ["# Accuracy report", "",
             f"Split: {a.split} | forms: {n} | rectified: {seg['rectified']} | failed: {len(failed)}", "",
             "Forms are synthetic: handwriting glyphs from the DHCD Test split pasted into the form template, with a "
             "simulated camera (perspective, uneven light, blur, noise). Models were trained only on Train glyphs. "
             "This is NOT accuracy on real handwritten forms.", "",
             "| Field | Forms | Exact match | CER |", "|---|---|---|---|"]
    csv_rows = [["field", "forms", "exact_match", "cer"]]
    for field in ("name", "date", "amount"):
        s = stats[field]
        em = s["exact"] / max(s["n"], 1)
        cer = s["edits"] / max(s["chars"], 1)
        lines.append(f"| {field} | {s['n']} | {100 * em:.1f}% | {100 * cer:.2f}% |")
        csv_rows.append([field, s["n"], round(em, 4), round(cer, 4)])
    lines += ["", "Date = day, month and year cells read separately and joined. "
              "Failed forms count as fully wrong. CER = character edits / reference characters.", "",
              f"Predicted dates that are valid calendar dates: {date_valid}/{seg['rectified']}", "",
              "## Field detection", "", "| Field | Detected boxes | Template fallback |", "|---|---|---|"]
    for key in L.BOXES:
        lines.append(f"| {key} | {seg[(key, 'detected')]} | {seg[(key, 'template-fallback')]} |")
    if failed:
        lines += ["", "## Forms that could not be rectified"] + [f"- {fn}: {why}" for fn, why in failed]
    wrong = [r for r in rows if not (r[3] and r[7] and r[10])]
    lines += ["", f"## Forms with at least one wrong field: {len(wrong)}", "",
              "| Form | Name (truth -> read) | Date (truth -> read) | Amount (truth -> read) |", "|---|---|---|---|"]
    for r in wrong[:15]:
        lines.append(f"| {r[0]} | {r[1]} -> {r[2]} | {r[4]} -> {r[5]} | {r[8]} -> {r[9]} |")

    out = PROJECT / "outputs"
    out.mkdir(exist_ok=True)
    report = "\n".join(lines)
    (out / "accuracy_report.md").write_text(report, encoding="utf-8")
    with open(out / "field_accuracy.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(csv_rows)
    with open(out / "form_predictions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["form", "name_truth", "name_pred", "name_ok", "date_truth", "date_pred", "date_valid",
                    "date_ok", "amount_truth", "amount_pred", "amount_ok"])
        w.writerows(rows)
    print(report)


if __name__ == "__main__":
    main()

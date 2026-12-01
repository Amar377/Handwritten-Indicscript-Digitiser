"""Gradio demo for the Handwritten IndicScript Form Digitiser.

  Local:  python src/app.py
  Colab:  import app; app.build_demo(examples).launch(share=True)
"""
import sys
from pathlib import Path

import cv2
import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_segment as S  # noqa: E402
import predict as P  # noqa: E402

_MODELS = None


def digitise(image):
    global _MODELS
    if image is None:
        return None, [], {"error": "Upload a form photo first."}
    if _MODELS is None:
        _MODELS = P.load_models()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    seg = S.segment_fields(gray)
    if "error" in seg:
        return None, [], {"error": seg["error"],
                          "hint": "The 4 black corner squares of the form must be visible in the photo."}
    res = P.predict_form(gray, models=_MODELS)
    page = cv2.cvtColor(seg["page"], cv2.COLOR_GRAY2RGB)
    for info in seg["fields"].values():
        x1, y1, x2, y2 = info["box"]
        cv2.rectangle(page, (x1, y1), (x2, y2), (0, 170, 0), 4)
    gallery = []
    for key, f in res["fields"].items():
        caption = "%s: %s   (confidence %.2f)" % (P.LABELS[key], f["text"] or "(nothing read)", f["confidence"])
        gallery.append((cv2.cvtColor(f["crop"], cv2.COLOR_GRAY2RGB), caption))
    out = {"name": res["name"], "date": res["date"], "date_valid": res["date_valid"], "amount": res["amount"]}
    if not res["date_valid"]:
        out["review"] = "Date is not a valid calendar date: please check it by hand."
    return page, gallery, out


def build_demo(examples=None):
    with gr.Blocks(title="Handwritten IndicScript Form Digitiser") as demo:
        gr.Markdown("# Handwritten IndicScript Form Digitiser\n"
                    "Upload a photo of a filled form. The 4 black corner squares must be visible.")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Form photo")
            page = gr.Image(label="Corrected page with detected fields")
        btn = gr.Button("Digitise", variant="primary")
        gallery = gr.Gallery(label="Detected sections, with the recognised text below each",
                             columns=5, height=300, object_fit="contain")
        out = gr.JSON(label="Digitised output")
        btn.click(digitise, inputs=inp, outputs=[page, gallery, out])
        if examples:
            gr.Examples(examples=examples, inputs=inp)
    return demo


if __name__ == "__main__":
    build_demo().launch()

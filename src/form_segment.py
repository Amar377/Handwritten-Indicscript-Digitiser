"""Form segmentation: corner markers -> rectified page -> detected field boxes -> field crops."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_layout as L  # noqa: E402

INSET = 9          # pixels trimmed inside each box so printed borders are excluded
MIN_IOU = 0.6      # a detected rectangle must overlap its template box at least this much


# The corner markers are large solid black squares; keep blobs with the right size, squareness and fill
def find_marker_candidates(gray):
    h, w = gray.shape
    scale = w / L.W
    expected = (L.MARKER * scale) ** 2
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.25 * expected or area > 3.0 * expected:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) < 1:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        fill = area / (rw * rh)
        if aspect > 1.4 or fill < 0.85:
            continue
        cands.append((cx, cy))
    return cands


# For each page corner, take the candidate marker closest to it
def pick_corner_markers(cands, w, h):
    """Return marker centres ordered TL, TR, BL, BR, or None."""
    if len(cands) < 4:
        return None
    chosen = []
    for x0, y0 in [(0, 0), (w, 0), (0, h), (w, h)]:
        best = min(cands, key=lambda c: (c[0] - x0) ** 2 + (c[1] - y0) ** 2)
        chosen.append(best)
    if len(set(chosen)) < 4:
        return None
    return np.float32(chosen)


def rectify(gray):
    h, w = gray.shape
    pts = pick_corner_markers(find_marker_candidates(gray), w, h)
    if pts is None:
        return None, "could not find the 4 corner markers"
    # Map the four detected marker centres onto the canonical 1240x1754 page
    M = cv2.getPerspectiveTransform(pts, np.float32(L.MARKER_CENTERS))
    page = cv2.warpPerspective(gray, M, (L.W, L.H), flags=cv2.INTER_CUBIC, borderValue=255)
    return page, None


# Dividing by a heavily blurred background makes paper white while ink stays dark
def flatten(page):
    """Divide out uneven lighting so paper is ~255 and ink stays dark."""
    bg = cv2.morphologyEx(page, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 25)
    flat = page.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def detect_boxes(flat):
    """Find rectangular frames from long printed horizontal and vertical lines."""
    # Dark pixels only; long horizontal and vertical runs are printed lines
    inv = (flat < 150).astype(np.uint8) * 255
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (90, 1)))
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50)))
    # Join broken line segments so each field frame becomes one closed contour
    grid = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 100 and h >= 60:
            rects.append((x, y, x + w, y + h))
    return rects


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def segment_fields(image):
    """image: path or grayscale array. Returns {'error': msg} or {'page', 'fields'}."""
    if isinstance(image, (str, Path)):
        image = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return {"error": "could not read image"}
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    page, err = rectify(image)
    if page is None:
        return {"error": err}
    flat = flatten(page)
    found = detect_boxes(flat)
    fields = {}
    for name, tbox in L.BOXES.items():
        best, best_iou = None, 0.0
        for r in found:
            v = iou(r, tbox)
            if v > best_iou:
                best, best_iou = r, v
        # Use the detected box if it overlaps the template enough, otherwise fall back to the template position
        if best is not None and best_iou >= MIN_IOU:
            box, how = best, "detected"
        else:
            box, how = tbox, "template-fallback"
        x1, y1, x2, y2 = box
        # Trim INSET pixels so the printed frame is not part of the crop
        crop = flat[y1 + INSET:y2 - INSET, x1 + INSET:x2 - INSET].copy()
        fields[name] = {"crop": crop, "box": box, "how": how, "iou": best_iou}
    return {"page": flat, "fields": fields}

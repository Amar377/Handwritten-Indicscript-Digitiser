"""Shared form layout: page size, corner markers, field boxes, Devanagari mapping."""

W, H = 1240, 1754          # canonical page size in pixels
MARKER = 70                # side of the black corner squares
MARGIN = 50                # distance of the markers from the page edge

_half = MARKER // 2
# Marker centres in canonical coordinates: top-left, top-right, bottom-left, bottom-right
MARKER_CENTERS = [
    (MARGIN + _half, MARGIN + _half),
    (W - MARGIN - _half, MARGIN + _half),
    (MARGIN + _half, H - MARGIN - _half),
    (W - MARGIN - _half, H - MARGIN - _half),
]

# Field boxes (x1, y1, x2, y2) in canonical page coordinates
BOXES = {
    "name": (150, 400, 1090, 520),
    "date_dd": (150, 650, 300, 770),
    "date_mm": (360, 650, 510, 770),
    "date_yyyy": (570, 650, 870, 770),
    "amount": (150, 900, 750, 1020),
}

# Standard DHCD class names -> Devanagari
DEVANAGARI = {
    "ka": "क", "kha": "ख", "ga": "ग", "gha": "घ", "kna": "ङ",
    "cha": "च", "chha": "छ", "ja": "ज", "jha": "झ", "yna": "ञ",
    "taamatar": "ट", "thaa": "ठ", "daa": "ड", "dhaa": "ढ", "adna": "ण",
    "tabala": "त", "tha": "थ", "da": "द", "dha": "ध", "na": "न",
    "pa": "प", "pha": "फ", "ba": "ब", "bha": "भ", "ma": "म",
    "yaw": "य", "ra": "र", "la": "ल", "waw": "व",
    "motosaw": "श", "petchiryakha": "ष", "patalosaw": "स", "ha": "ह",
    "chhya": "क्ष", "tra": "त्र", "gya": "ज्ञ",
}


def class_to_char(class_name):
    """'character_27_ra' -> 'र'   |   'digit_3' -> '3'"""
    parts = class_name.split("_", 2)
    if parts[0] == "digit":
        return parts[1]
    return DEVANAGARI.get(parts[2], "?")

# src/segment.py
import cv2
import json
import numpy as np
from pathlib import Path

def segment_form_fields(rectified_img, template_path='src/template.json'):
    with open(template_path, 'r') as f:
        template = json.load(f)

    fields_crops = {}

    for field_name, field_info in template['fields'].items():
        bbox = field_info['bbox']
        x1, y1, x2, y2 = bbox

        # Extract crop with minor cushion padding
        crop = rectified_img[max(0, y1-5):min(1754, y2+5), max(0, x1-5):min(1240, x2+5)]

        # Erase box borders dynamically
        binary = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)

        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

        border_mask = cv2.add(detect_horizontal, detect_vertical)
        clean_crop = cv2.bitwise_and(crop, cv2.bitwise_not(border_mask))

        fields_crops[field_name] = clean_crop

    return fields_crops

if __name__ == '__main__':
    print("Segment module defined.")
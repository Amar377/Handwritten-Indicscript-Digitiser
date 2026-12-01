import os
import json
import random
import pandas as pd
import numpy as np
import cv2
from pathlib import Path

def load_template(template_path='src/template.json'):
    with open(template_path, 'r') as f:
        return json.load(f)

def generate_mock_forms(num_forms=10, split='train'):
    template = load_template()
    W, H = template['width'], template['height']

    # Load generated synthetic segments metadata
    labels_df = pd.read_csv('data/synthetic/labels.csv')
    split_df = labels_df[labels_df['split'] == split]

    names_df = split_df[split_df['field_type'] == 'name']
    dates_df = split_df[split_df['field_type'] == 'date']
    amounts_df = split_df[split_df['field_type'] == 'amount']

    output_dir = Path(f'data/forms/{split}')
    output_dir.mkdir(parents=True, exist_ok=True)

    ground_truth = []

    for idx in range(num_forms):
        # 1. Create a blank white page
        canvas = np.ones((H, W), dtype=np.uint8) * 255

        # Draw formal form margins and printed borders
        cv2.rectangle(canvas, (50, 50), (W-50, H-50), (180), 3) # Outer frame
        cv2.putText(canvas, "DIGITAL INDIA - DEMO DEVANAGARI DIGITISER", (180, 150),
                    cv2.FONT_HERSHEY_TRIPLEX, 1.2, (50), 2)

        # Retrieve a random item from each category
        name_row = names_df.sample(1).iloc[0]
        date_row = dates_df.sample(1).iloc[0]
        amt_row = amounts_df.sample(1).iloc[0]

        # Draw fields onto the form
        for f_name, row in [('name', name_row), ('date', date_row), ('amount', amt_row)]:
            bbox = template['fields'][f_name]['bbox']
            label_txt = template['fields'][f_name]['label']

            # Draw bounding box guidelines on form
            cv2.putText(canvas, label_txt, (bbox[0], bbox[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80), 2)
            cv2.rectangle(canvas, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (100), 2)

            # Load handwritten text strip
            strip_path = Path('data/synthetic') / split / row['filename']
            strip_img = cv2.imread(str(strip_path), cv2.IMREAD_GRAYSCALE)

            if strip_img is not None:
                # Resize strip to fit inside bounding box
                bw = bbox[2] - bbox[0] - 20
                bh = bbox[3] - bbox[1] - 20

                h_s, w_s = strip_img.shape
                scale = min(bw/w_s, bh/h_s)
                nw, nh = int(w_s * scale), int(h_s * scale)

                resized_strip = cv2.resize(strip_img, (nw, nh))

                # Superimpose with minimum operations (for smooth dark overlaps)
                py = bbox[1] + (bbox[3] - bbox[1] - nh) // 2
                px = bbox[0] + 10
                canvas[py:py+nh, px:px+nw] = np.minimum(canvas[py:py+nh, px:px+nw], resized_strip)

        # 2. Camera Acquisition Simulation (Perspective Warp & Shadows)
        src_pts = np.float32([[0, 0], [W, 0], [0, H], [W, H]])
        dst_pts = np.float32([
            [random.randint(20, 50), random.randint(20, 50)],
            [W - random.randint(20, 50), random.randint(20, 50)],
            [random.randint(20, 50), H - random.randint(20, 50)],
            [W - random.randint(20, 50), H - random.randint(20, 50)]
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        distorted_canvas = cv2.warpPerspective(canvas, M, (W, H), borderValue=240)

        # Non-uniform shadow gradient overlay
        X, Y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
        shadow = 1.0 - 0.25 * (1.0 - X) * (1.0 - Y)
        distorted_canvas = (distorted_canvas * shadow).astype(np.uint8)

        # Save structured layout doc
        form_path = output_dir / f"form_{idx}.png"
        cv2.imwrite(str(form_path), distorted_canvas)

        ground_truth.append({
            'filename': f"form_{idx}.png",
            'name_label': name_row['label'],
            'date_label': date_row['label'],
            'amount_label': amt_row['label']
        })

    with open(output_dir / 'labels.json', 'w') as f:
        json.dump(ground_truth, f, indent=4)

    print(f"Generated {num_forms} synthetic forms in {output_dir}")

if __name__ == '__main__':
    random.seed(42)
    generate_mock_forms(num_forms=15, split='train')
    generate_mock_forms(num_forms=5, split='test')
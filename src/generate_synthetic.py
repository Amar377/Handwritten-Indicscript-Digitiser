import os
import csv
import random
from pathlib import Path
import cv2
import numpy as np
import sys

# Ensure src is in Python path
sys.path.append(str(Path(__file__).parent))
from synth import generate_name_strip, generate_digit_strip

def run_data_generation():
    raw_dir = Path('/content/data/raw')
    synthetic_dir = Path('data/synthetic')
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    train_dir = raw_dir / 'DevanagariHandwrittenCharacterDataset' / 'Train'
    test_dir = raw_dir / 'DevanagariHandwrittenCharacterDataset' / 'Test'

    if not train_dir.exists():
        raise FileNotFoundError(f"Raw dataset Train directory not found at: {train_dir}")

    print(f"Using Train source: {train_dir}")
    print(f"Using Test source: {test_dir}")

    train_classes = list(train_dir.iterdir())
    digit_dirs_train = [d for d in train_classes if 'digit' in d.name]
    char_dirs_train = [d for d in train_classes if 'character' in d.name]

    test_classes = list(test_dir.iterdir())
    digit_dirs_test = [d for d in test_classes if 'digit' in d.name]
    char_dirs_test = [d for d in test_classes if 'character' in d.name]

    def get_all_images(dir_list):
        paths = []
        for d in dir_list:
            paths.extend(list(d.glob('*.png')))
        return paths

    train_digits = get_all_images(digit_dirs_train)
    train_chars = get_all_images(char_dirs_train)
    test_digits = get_all_images(digit_dirs_test)
    test_chars = get_all_images(char_dirs_test)

    random.seed(42)
    np.random.seed(42)
    metadata = []

    # Generate Train (500 per type) and Test (100 per type)
    for split, digits, chars, count in [('train', train_digits, train_chars, 500), ('test', test_digits, test_chars, 100)]:
        split_dir = synthetic_dir / split
        split_dir.mkdir(exist_ok=True)

        for idx in range(count):
            # 1. Names
            num_chars = random.randint(3, 7)
            name_img, name_lbl = generate_name_strip(chars, num_chars, seed=idx)
            if name_img is not None:
                filename = f"name_{idx}.png"
                cv2.imwrite(str(split_dir / filename), name_img)
                metadata.append([split, 'name', filename, name_lbl])

            # 2. Dates
            date_img, date_lbl = generate_digit_strip(digits, 8, is_date=True, seed=idx)
            if date_img is not None:
                filename = f"date_{idx}.png"
                cv2.imwrite(str(split_dir / filename), date_img)
                metadata.append([split, 'date', filename, date_lbl])

            # 3. Amounts
            num_digits = random.randint(2, 6)
            amt_img, amt_lbl = generate_digit_strip(digits, num_digits, is_date=False, seed=idx)
            if amt_img is not None:
                filename = f"amount_{idx}.png"
                cv2.imwrite(str(split_dir / filename), amt_img)
                metadata.append([split, 'amount', filename, amt_lbl])

    with open(synthetic_dir / 'labels.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'field_type', 'filename', 'label'])
        writer.writerows(metadata)

    print(f"Successfully generated synthetic datasets! Metadata logged to: {synthetic_dir / 'labels.csv'}")

if __name__ == '__main__':
    run_data_generation()
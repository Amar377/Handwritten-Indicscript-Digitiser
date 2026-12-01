import os
import random
import numpy as np
import cv2
import yaml
from pathlib import Path

def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def preprocess_char_img(img_path):
    # Load image as grayscale
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Tight crop to bounding box of white character (foreground > 10)
    coords = cv2.findNonZero(img)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        if w > 1 and h > 1:
            img = img[y:y+h, x:x+w]

    # Resize to standard size (32x32)
    img = cv2.resize(img, (32, 32))
    # Invert polarity to achieve dark ink on light background
    img = cv2.bitwise_not(img)
    return img

def apply_augmentations(img, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    h, w = img.shape
    
    # Mild rotation within (-5, 5) degrees
    angle = random.uniform(-5, 5)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    
    # Random stroke-width alterations
    if random.random() < 0.3:
        kernel = np.ones((2,2), np.uint8)
        if random.random() < 0.5:
            img = cv2.erode(img, kernel, iterations=1)
        else:
            img = cv2.dilate(img, kernel, iterations=1)
            
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3,3), 0)
    return img

def generate_name_strip(char_paths, num_chars, seed=None):
    if seed is not None:
        random.seed(seed)
    chosen_paths = random.choices(char_paths, k=num_chars)
    char_images = []
    labels = []
    
    for path in chosen_paths:
        img = preprocess_char_img(path)
        if img is not None:
            lbl = Path(path).parent.name
            char_images.append(img)
            labels.append(lbl)
            
    if not char_images:
        return None, ""
        
    strip_h = 48
    strip_w = len(char_images) * 32 + 40
    canvas = np.ones((strip_h, strip_w), dtype=np.uint8) * 255
    
    curr_x = 10
    for img in char_images:
        img = apply_augmentations(img, seed=seed)
        y_offset = random.randint(4, 12)
        canvas[y_offset:y_offset+32, curr_x:curr_x+32] = img
        spacing = random.randint(-4, 4)
        curr_x += (32 + spacing)
        
    return canvas[:, :curr_x + 10], " ".join(labels)

def generate_digit_strip(digit_paths, num_digits, is_date=False, seed=None):
    if seed is not None:
        random.seed(seed)
    chosen_paths = random.choices(digit_paths, k=num_digits)
    digit_images = []
    labels = []
    
    for path in chosen_paths:
        img = preprocess_char_img(path)
        if img is not None:
            lbl = Path(path).parent.name.split('_')[-1]
            digit_images.append(img)
            labels.append(lbl)
            
    if not digit_images:
        return None, ""
        
    if is_date:
        strip_h = 48
        strip_w = len(digit_images) * 32 + 60
        canvas = np.ones((strip_h, strip_w), dtype=np.uint8) * 255
        curr_x = 10
        for idx, img in enumerate(digit_images):
            img = apply_augmentations(img, seed=seed)
            y_offset = 8
            canvas[y_offset:y_offset+32, curr_x:curr_x+32] = img
            curr_x += 32
            if idx in [1, 3]:
                cv2.line(canvas, (curr_x + 4, 6), (curr_x + 8, 42), (100), 2)
                curr_x += 16
        return canvas[:, :curr_x + 10], " ".join(labels)
    else:
        strip_h = 48
        strip_w = len(digit_images) * 32 + 20
        canvas = np.ones((strip_h, strip_w), dtype=np.uint8) * 255
        curr_x = 10
        for img in digit_images:
            img = apply_augmentations(img, seed=seed)
            y_offset = 8
            canvas[y_offset:y_offset+32, curr_x:curr_x+32] = img
            curr_x += 32 + random.randint(-2, 2)
        return canvas[:, :curr_x + 10], " ".join(labels)
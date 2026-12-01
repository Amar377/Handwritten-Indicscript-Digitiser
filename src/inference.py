# src/inference.py
import sys
import cv2
import torch
import json
from pathlib import Path
from preprocess import rectify_perspective
from segment import segment_form_fields
from models import CRNN
from train import LabelConverter

def load_model_for_field(field_type, classes_list, device):
    converter = LabelConverter(classes_list)
    model = CRNN(num_classes=len(converter.classes)).to(device)
    model_path = Path(f'models/checkpoints/{field_type}/best.pt')

    if model_path.exists():
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
        print(f"Loaded best weights for {field_type.upper()} model.")
    else:
        print(f"WARNING: Best checkpoint not found at {model_path}. Using random initialization!")

    model.eval()
    return model, converter

def transcribe_form(image_path, device='cpu'):
    # 1. Page deskewing
    rectified = rectify_perspective(image_path)
    if rectified is None:
        print(f"Error: Failed to process document at {image_path}")
        return None

    # 2. Field segmentation
    crops = segment_form_fields(rectified)

    raw_dir = Path('/content/data/raw')
    train_dir = raw_dir / 'DevanagariHandwrittenCharacterDataset' / 'Train'
    consonants = [d.name for d in train_dir.iterdir() if 'character' in d.name]
    digits = [d.name for d in train_dir.iterdir() if 'digit' in d.name]

    fields_config = {
        'date': digits,
        'amount': digits,
        'name': consonants
    }

    results = {}
    # 3. Model transcriptions
    for field_name, crop_img in crops.items():
        classes = fields_config[field_name]
        model, converter = load_model_for_field(field_name, classes, device)

        h, w = crop_img.shape
        new_w = int(w * (32 / h))
        img_resized = cv2.resize(crop_img, (max(32, new_w), 32))
        img_tensor = torch.FloatTensor(img_resized).unsqueeze(0).unsqueeze(0) / 255.0

        with torch.no_grad():
            preds = model(img_tensor.to(device))
            preds_size = torch.IntTensor([preds.size(0)] * preds.size(1))
            _, max_indices = preds.max(2)
            max_indices = max_indices.transpose(1, 0).contiguous().view(-1)
            decoded = converter.decode(max_indices.cpu().numpy(), preds_size.numpy())
            results[field_name] = decoded[0] if decoded else ''

    return results

if __name__ == '__main__':
    # Test on the first form in test set
    test_form = 'data/forms/test/form_0.png'
    if Path(test_form).exists():
        print(f"Executing inference on test document: {test_form}")
        transcriptions = transcribe_form(test_form)
        print("\n--- Decoded Form Content ---")
        print(json.dumps(transcriptions, indent=4))
    else:
        print("No sample test forms found to execute pipeline.")
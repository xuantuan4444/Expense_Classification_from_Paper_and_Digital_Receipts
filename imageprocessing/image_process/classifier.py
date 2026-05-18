# classifier.py
import re
import joblib

# 1. Hàm preprocess giống hệt lúc train
def simple_preprocess(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"[^0-9a-zA-ZÀ-Ỹà-ỹ\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# 2. Hàm build text từ JSON OCR
def build_text_from_ocr(ocr_dict: dict) -> str:
    parts = []

    if "merchant" in ocr_dict and ocr_dict["merchant"]:
        parts.append(str(ocr_dict["merchant"]))

    if "note" in ocr_dict and ocr_dict["note"]:
        parts.append(str(ocr_dict["note"]))
    
    return " - ".join(parts)

# 3. Load model (chỉ load 1 lần)
MODEL_PATH = "imageprocessing/image_process/classify_models/bill_classifier_final.joblib"
clf = joblib.load(MODEL_PATH)

# 4. Hàm dự đoán từ output OCR
def classify_from_ocr(ocr_dict: dict) -> str:
    text_raw = build_text_from_ocr(ocr_dict)
    text_clean = simple_preprocess(text_raw)
    pred = clf.predict([text_clean])[0]
    return pred

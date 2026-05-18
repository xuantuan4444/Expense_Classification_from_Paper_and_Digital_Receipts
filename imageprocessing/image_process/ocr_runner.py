import os
import cv2
import json
import re
import numpy as np
from typing import List, Dict, Any, Optional

from utils import detect_reader
from rapidfuzz import fuzz

KEYWORDS = {
    "MERCHANT": [
        "Tới tài khoản", "Đến:", "Nhà cung cấp", 
        "Nơi nhận", "Đơn vị thụ hưởng",
        "Nhà mạng"
    ],
    "NOTE": [
        "Mô tả", "Lời nhắn", "Nội dung", "Ghi chú", "Tin nhắn", 
        "Lý do", "Diễn giải", "Nội dung chuyển tiền"
    ],
    "TIME": ["Thời gian", "Ngày giao dịch", "Ngày giờ", "Thời điểm"],
    "CODE": ["Mã giao dịch", "Số tham chiếu", "Mã đơn hàng", "Số bút toán", "Mã đơn", "Mã giao dịch:"]
}

STOP_LABELS = (
    KEYWORDS["TIME"]
    + KEYWORDS["CODE"]
    + KEYWORDS["MERCHANT"]
    + KEYWORDS["NOTE"]
    + [
        "Danh mục", "Tổng phí", "Trạng thái", "Tài khoản/thẻ",
        "Thông tin đơn hàng", "Dịch vụ", "Cửa hàng", "Mã đơn hàng",
        "Quản lý chi tiêu", "Tính vào chi tiêu", "Liên hệ hỗ trợ",
        "Bạn gặp vấn đề với giao dịch này?"
        
    ]
)

def is_label_line(text: str, conf: float) -> bool:
    """Một dòng được xem là label nếu conf cao và CHỨA keyword/nhãn quen thuộc."""
    if conf < 0.65:
        return False
    lower = text.strip().lower()
    return any(k.lower() in lower for k in STOP_LABELS)

def find_value_after_keywords(lines: List[str], keywords: List[str], max_lines: int = 1, fuzzy_threshold: int = 70) -> Optional[str]:
    """
    Tìm keyword (hỗ trợ fuzzy matching) và lấy tối đa max_lines dòng tiếp theo.
    fuzzy_threshold: similarity score minimum (0-100), default 70
    """
    for i, line in enumerate(lines):
        line_clean = line.strip().lower()
        
        for kw in keywords:
            # Exact match
            if kw.lower() in line_clean:
                # 1. Nội dung cùng dòng
                match_inline = re.search(f"{kw}[:\s]+(.+)", line, re.IGNORECASE)
                if match_inline:
                    return match_inline.group(1).strip()
                
                # 2. Lấy N dòng tiếp theo
                collected = []
                for j in range(1, max_lines + 1):
                    if i + j >= len(lines):
                        break
                    next_line = lines[i+j].strip()
                    
                    # Dừng khi gặp label keyword khác
                    label_keywords = KEYWORDS["TIME"] + KEYWORDS["CODE"] + ["Mã giao dịch", "Thời gian", "Dịch vụ", "Cửa hàng", "Mô tả", "Lời nhắn"]
                    is_label = any(next_line.lower() == k.lower() for k in label_keywords)
                    
                    if is_label:
                        break
                    if next_line and len(next_line) > 1:
                        collected.append(next_line)
                
                if collected:
                    return " ".join(collected)
            
            # Fuzzy match nếu không exact match
            else:
                similarity = fuzz.ratio(kw.lower(), line_clean)
                if similarity >= fuzzy_threshold:
                    print(f"[DEBUG fuzzy] Matched '{kw}' to '{line}' with score {similarity}")
                    # Lấy dòng tiếp theo tương tự như exact match
                    collected = []
                    for j in range(1, max_lines + 1):
                        if i + j >= len(lines):
                            break
                        next_line = lines[i+j].strip()
                        
                        label_keywords = KEYWORDS["TIME"] + KEYWORDS["CODE"] + ["Mã giao dịch", "Thời gian", "Dịch vụ", "Cửa hàng", "Mô tả", "Lời nhắn"]
                        is_label = any(next_line.lower() == k.lower() for k in label_keywords)
                        
                        if is_label:
                            break
                        if next_line and len(next_line) > 1:
                            collected.append(next_line)
                    
                    if collected:
                        return " ".join(collected)
    
    return None

def run_easyocr_on_array(img_bgr) -> List[Dict[str, Any]]:
    """Chạy EasyOCR trên numpy BGR image (cv2 image)."""
    if detect_reader is None:
        raise RuntimeError("EasyOCR reader chưa khởi tạo.")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = detect_reader.readtext(img_rgb, detail=1, paragraph=False)
    parsed = []
    for bbox, text, conf in results:
        parsed.append({"bbox": bbox, "text": text, "conf": float(conf)})
    return parsed

def run_easyocr_on_path(image_path: str) -> List[Dict[str, Any]]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")
    return run_easyocr_on_array(img)

# ---------------------------
# Amount extraction (MoMo sign-based; TCB simple numeric)
# ---------------------------
def extract_amount(text: str, bill_type: str = None) -> Optional[Dict[str, Any]]:
    """
    Trích amount từ text:
    - MoMo: dựa vào ký hiệu đ/đòng (hỗ trợ 'd' ASCII và 'đ' Unicode, cũng như '₫')
    - Techcombank: lấy VND..., transaction_type = unknown (brightness detect xử lý sau)
    - Fallback: generic số (không ưu tiên)
    """
    result = {"amount": None, "currency": None, "sign": None, "transaction_type": "unknown"}
    if not text:
        return result

    # chuẩn hoá lỗi OCR phổ biến: O/o -> 0
    txt = text.replace('O', '0').replace('o', '0')

    # --- MoMo: chấp nhận 'd' ASCII, 'đ' Unicode, hoặc '₫' ---
    # +/ - có thể kề hoặc có 1 khoảng trắng
    momo_pattern = r'([+\-])\s*(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?)\s*[dDđ₫]'
    momo_match = re.search(momo_pattern, txt)
    if momo_match:
        sign = momo_match.group(1)
        amount = momo_match.group(2)
        # chuẩn hoá: remove separators
        amount_clean = amount.replace('.', '').replace(',', '')
        result.update({"amount": amount_clean, "currency": "đ", "sign": sign,
                       "transaction_type": "income" if sign == "+" else "expense"})
        # debug
        print(f"[extract_amount] MoMo matched: sign={sign}, raw={amount}, cleaned={amount_clean}")
        return result

    # --- Techcombank: tìm VND (leave transaction_type unknown -> brightness decides) ---
    tcb_pattern = r'([+\-]?)\s*VND\s*[:\-]?\s*([\d\.,]+)|([\d\.,]+)\s*(?:VND|vnd)'
    tcb_match = re.search(tcb_pattern, txt, re.IGNORECASE)
    if tcb_match:
        # capture group 2 or 3 depending on which side matched
        amount = tcb_match.group(2) if tcb_match.group(2) else tcb_match.group(3)
        amount = (amount or "").replace('O', '0').replace('o', '0')
        amount_clean = amount.replace('.', '').replace(',', '')
        result.update({"amount": amount_clean, "currency": "VND", "sign": None, "transaction_type": "unknown"})
        print(f"[extract_amount] TCB matched: raw={amount}, cleaned={amount_clean}")
        return result

    # --- Generic fallback: tìm số dài (không ưu tiên) ---
    generic_pattern = r'(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?)'
    match = re.search(generic_pattern, txt)
    if match:
        amt = match.group(1)
        amt_clean = amt.replace('.', '').replace(',', '')
        result["amount"] = amt_clean
        print(f"[extract_amount] Generic matched: raw={amt}, cleaned={amt_clean}")
    return result

def extract_date(text: str) -> Optional[str]:
    for p in [r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})\b',
              r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2})\b',
              r'\b(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})\b']:
        m = re.search(p, text)
        if m:
            return m.group(1)
    return None

def extract_merchant_from_ocr_results(easyocr_results: List[Dict[str, Any]], ocr_text: str = None) -> Optional[str]:
    """Trích merchant: So fuzzy từng dòng với tất cả keyword, lấy dòng tiếp theo sau dòng có điểm cao nhất vượt ngưỡng (ưu tiên dòng sau cùng). Fallback: dòng đầu tiên hợp lệ."""
    fuzzy_threshold = 80
    best_idx = -1
    best_score = -1
    best_kw = None
    if ocr_text:
        lines = ocr_text.split('\n')
        for i, line in enumerate(lines):
            line_clean = line.strip().lower()
            for kw in KEYWORDS["MERCHANT"]:
                score = fuzz.ratio(kw.lower(), line_clean)
                if score > best_score:
                    best_score = score
                    best_idx = i
                    best_kw = kw
        # Nếu có dòng vượt ngưỡng, lấy dòng tiếp theo làm merchant
        if best_score >= fuzzy_threshold and best_idx+1 < len(lines):
            merchant_candidate = lines[best_idx+1].strip()
            if merchant_candidate and len(merchant_candidate) > 2:
                return merchant_candidate
    # Fallback: lấy dòng đầu tiên (hợp lệ: không có amount, length > 2)
    high_conf = [r for r in easyocr_results if r["conf"] > 0.5]
    seq = high_conf if high_conf else easyocr_results
    sorted_by_y = sorted(seq, key=lambda r: r["bbox"][0][1])
    for r in sorted_by_y[:5]:
        t = r["text"].strip()
        if len(t) > 2 and not re.search(r'\d{1,3}[.,]\d+', t):
            return t
    return None

def extract_note_from_ocr_results(easyocr_results: List[Dict[str, Any]], ocr_text: str = None) -> Optional[str]:
    """Trích note: gom nhiều dòng sau keyword cho tới khi gặp label."""
    if not ocr_text:
        return None

    lines = ocr_text.split('\n')
    print(f"[DEBUG extract_note] Total lines: {len(lines)}")
    print(f"[DEBUG extract_note] Looking for keywords: {KEYWORDS['NOTE']}")

    for i, line in enumerate(lines):
        line_lower = line.strip().lower()

        # match keyword (exact + fuzzy)
        matched = False
        for kw in KEYWORDS["NOTE"]:
            if kw.lower() in line_lower:
                matched = True
                break
            if fuzz.ratio(kw.lower(), line_lower) >= 75:
                matched = True
                break
        if not matched:
            continue

        print(f"[DEBUG] Found keyword at line {i}: {line}")

        # Nội dung cùng dòng
        for kw in KEYWORDS["NOTE"]:
            match_inline = re.search(f"{kw}[:\\s]+(.+)", line, re.IGNORECASE)
            if match_inline:
                return match_inline.group(1).strip()

        # Gom các dòng tiếp theo cho tới khi gặp label
        collected = []
        for j in range(1, len(lines)):
            if i + j >= len(lines):
                break
            next_line = lines[i + j].strip()
            print(f"[DEBUG] Checking line {i+j}: '{next_line}'")

            # Xác định có phải label không (dựa trên OCR conf + STOP_LABELS)
            is_label = False
            for ocr_result in easyocr_results:
                if ocr_result["text"].strip().lower() == next_line.lower():
                    if is_label_line(ocr_result["text"], ocr_result["conf"]):
                        print(f"[DEBUG] '{next_line}' is a LABEL (conf={ocr_result['conf']}) -> STOP")
                        is_label = True
                        break
            if is_label:
                break

            if next_line and len(next_line) > 1:
                print(f"[DEBUG] Adding '{next_line}' to collected")
                collected.append(next_line)

        if collected:
            result = " ".join(collected)
            print(f"[DEBUG] Final note: '{result}'")
            return result

    return None



def extract_fields_from_ocr_results(easyocr_results: List[Dict[str, Any]], bill_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Trích fields từ OCR results dùng keywords-based extraction.
    """
    # Tạo text với newline để preserve dòng (cho keywords extraction)
    text_with_newlines = "\n".join([r["text"].strip() for r in easyocr_results])
    
    # Combine cho regex (amount, date) - dùng space vẫn được
    combined = " ".join([r["text"] for r in easyocr_results])
    
    # Dùng keywords để trích merchant, note, date
    merchant = extract_merchant_from_ocr_results(easyocr_results, ocr_text=text_with_newlines)
    note = extract_note_from_ocr_results(easyocr_results, ocr_text=text_with_newlines)
    date = extract_date(combined)
    
    # Amount vẫn dùng regex như cũ
    amount_info = extract_amount(combined, bill_type=bill_type)
    
    return {
        "merchant": merchant,
        "amount": amount_info.get("amount"),
        "amount_info": amount_info,
        "date": date,
        "note": note
    }



# ---------------------------
# Brightness-based detector for Techcombank
# ---------------------------
def detect_transaction_type_from_brightness(easyocr_results: List[Dict[str, Any]], clean_array, bill_type: Optional[str] = None) -> str:
    """
    Techcombank: phân biệt expense/income bằng độ đậm chữ (stddev, min/max pixel) thay vì chỉ brightness.
    Debug: lưu ảnh ROI, vẽ bbox, in stddev/min/max.
    """
    import cv2
    print("[DEBUG] >>> Entered detect_transaction_type_from_brightness")
    if bill_type != "techcombank":
        print("[DEBUG] Bill type is not techcombank, returning 'unknown'")
        return "unknown"
    if clean_array is None or not easyocr_results:
        print("[DEBUG] clean_array is None or easyocr_results is empty, returning 'unknown'")
        return "unknown"


    # Tìm bbox của 'VND' và số tiền liền kề phía sau, rồi gộp lại
    vnd_idx = None
    amount_idx = None
    print("[DEBUG] Searching for VND and amount bbox in OCR results...")
    for idx, r in enumerate(easyocr_results):
        t = r["text"].strip()
        print(f"   [DEBUG] OCR line {idx}: '{t}' bbox={r['bbox']}")
        if vnd_idx is None and 'VND' in t.upper():
            vnd_idx = idx
        # Số tiền: phải là số có dấu phẩy hoặc chấm, và đứng ngay sau VND
        if vnd_idx is not None and idx == vnd_idx + 1:
            if re.match(r'\d{1,3}([.,]\d{3})*', t):
                amount_idx = idx
                break
    if vnd_idx is not None and amount_idx is not None:
        # Gộp 2 bbox
        bboxes = [easyocr_results[vnd_idx]["bbox"], easyocr_results[amount_idx]["bbox"]]
        pts = np.concatenate([np.array(b, dtype=np.int32) for b in bboxes], axis=0)
        x_min, x_max = int(pts[:,0].min()), int(pts[:,0].max())
        y_min, y_max = int(pts[:,1].min()), int(pts[:,1].max())
        print(f"[DEBUG] Gộp bbox VND + amount: x_min={x_min}, x_max={x_max}, y_min={y_min}, y_max={y_max}")
    elif vnd_idx is not None:
        # Chỉ có VND
        pts = np.array(easyocr_results[vnd_idx]["bbox"], dtype=np.int32)
        x_min, x_max = int(pts[:,0].min()), int(pts[:,0].max())
        y_min, y_max = int(pts[:,1].min()), int(pts[:,1].max())
        print(f"[DEBUG] Chỉ bbox VND: x_min={x_min}, x_max={x_max}, y_min={y_min}, y_max={y_max}")
    else:
        print("[DEBUG] Không tìm thấy bbox VND, trả về 'unknown'")
        return "unknown"

    pad_x = max(2, int((x_max - x_min) * 0.2))
    x_min = max(0, x_min - pad_x)
    x_max = min(clean_array.shape[1], x_max + pad_x)
    y_min = max(0, y_min - 2)
    y_max = min(clean_array.shape[0], y_max + 2)
    print(f"[DEBUG] Expanded bbox: x_min={x_min}, x_max={x_max}, y_min={y_min}, y_max={y_max}")

    roi = clean_array[y_min:y_max, x_min:x_max]
    print(f"[DEBUG] ROI shape: {roi.shape}, ROI size: {roi.size}")
    if roi.size == 0:
        print("[DEBUG] ROI size is 0, returning 'unknown'")
        return "unknown"

    # Lưu ảnh ROI và bbox để debug
    debug_roi_path = "output_images/debug_roi.jpg"
    try:
        cv2.imwrite(debug_roi_path, roi)
        print(f"[DEBUG] Saved ROI image to {debug_roi_path}")
    except Exception as e:
        print(f"[DEBUG] Failed to save ROI image: {e}")

    debug_bbox_path = "output_images/debug_bbox.jpg"
    try:
        img_vis = clean_array.copy()
        if len(img_vis.shape) == 2:
            img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(img_vis, (x_min, y_min), (x_max, y_max), (0,255,0), 2)
        cv2.imwrite(debug_bbox_path, img_vis)
        print(f"[DEBUG] Saved bbox image to {debug_bbox_path}")
    except Exception as e:
        print(f"[DEBUG] Failed to save bbox image: {e}")

    # Chuyển ROI về grayscale nếu cần
    if len(roi.shape) == 3:
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        roi_gray = roi

    avg = float(np.mean(roi_gray))
    stddev = float(np.std(roi_gray))
    min_pixel = int(np.min(roi_gray))
    max_pixel = int(np.max(roi_gray))
    print(f"[DEBUG] ROI stats: avg_brightness={avg:.2f}, stddev={stddev:.2f}, min={min_pixel}, max={max_pixel}")

    # Phân loại thử nghiệm: chữ đen (expense) sẽ có stddev cao hơn chữ xám (income)
    # Bạn có thể điều chỉnh ngưỡng stddev cho phù hợp thực tế
    if stddev > 40:
        result = "expense"
    else:
        result = "income"
    print(f"[DEBUG] Transaction type detected: {result} (stddev={stddev:.2f})")
    return result


# ---------------------------
# Expense-category classifier wrapper
# ---------------------------
def classify_expense_category(fields: Dict[str, Any], transaction_type: Optional[str] = None) -> Optional[str]:
    if transaction_type == "income":
        return "income"
    if transaction_type == "expense":
        # Gọi mô hình bill_classifier (joblib) với input là merchant + note
        import joblib
        import os
        model_path = "imageprocessing/image_process/classify_models/bill_classifier_final.joblib"
        try:
            clf = joblib.load(model_path)
        except Exception as e:
            print(f"⚠️ Không load được mô hình bill_classifier: {e}")
            return None
        merchant = fields.get("merchant", "") or ""
        note = fields.get("note", "") or ""
        # Tạo input cho model: nối merchant + note thành 1 chuỗi
        input_text = f"{merchant} {note}".strip()
        X = [input_text]
        try:
            pred = clf.predict(X)
            return str(pred[0])
        except Exception as e:
            print(f"⚠️ Lỗi khi predict với bill_classifier: {e}")
            return None
    return "unknown"

# ---------------------------
# Main flow: OCR -> fields -> transaction_type separation by bill_type
# ---------------------------
def ocr_and_classify_full(processed_image_path: Optional[str] = None, processed_array = None,
                          bill_type: Optional[str] = None, save_json: bool = True) -> Dict[str, Any]:
    """
    Full pipeline:
    - Run OCR
    - Extract fields (amount_info)
    - Decide transaction_type:
        * if bill_type == 'momo' -> use sign from amount_info (if present)
        * if bill_type == 'techcombank' -> use brightness detector (ignores sign)
        * else: prefer sign if present, else unknown
    - Classify expense category only when transaction_type == 'expense'
    """
    if processed_array is None and processed_image_path is None:
        raise ValueError("Need processed_image_path or processed_array")

    # 1) OCR
    if processed_array is None:
        easyocr_results = run_easyocr_on_path(processed_image_path)
    else:
        easyocr_results = run_easyocr_on_array(processed_array)

    # 2) fields
    fields = extract_fields_from_ocr_results(easyocr_results, bill_type=bill_type)
    amount_info = fields.get("amount_info", {}) if fields else {}
    transaction_type = amount_info.get("transaction_type", "unknown")
    sign = amount_info.get("sign", None)

    # 3) Decide transaction_type by bill_type
    if bill_type == "momo":
        # Use sign-based logic only
        if sign in ("+", "-"):
            transaction_type = "income" if sign == "+" else "expense"
        else:
            # cannot determine from sign -> leave unknown
            transaction_type = "unknown"

    elif bill_type == "techcombank":
        print("[DEBUG] Calling detect_transaction_type_from_brightness for Techcombank")
        print("   🔍 Techcombank: using brightness-based transaction detection...")
        transaction_type = detect_transaction_type_from_brightness(easyocr_results, processed_array, bill_type=bill_type)
        # set sign for convenience
        if transaction_type == "expense":
            amount_info["sign"] = "-"
        elif transaction_type == "income":
            amount_info["sign"] = None
        amount_info["transaction_type"] = transaction_type
        fields["amount_info"] = amount_info

    else:
        # Unknown bill type: prefer sign if present, else unknown
        print("alooooooooooooo")
        if sign in ("+", "-"):
            transaction_type = "income" if sign == "+" else "expense"
        else:
            transaction_type = "unknown"

    # 4) expense category
    expense_category = classify_expense_category(fields, transaction_type=transaction_type)

    # 5) build output
    ocr_dict = {"merchant": fields.get("merchant",""), "note": fields.get("note","") or ""}
    out = {"easyocr_results": easyocr_results,
           "fields": fields,
           "transaction_type": transaction_type,
           "expense_category": expense_category,
           "ocr_dict": ocr_dict}

    if save_json:
        name = os.path.splitext(os.path.basename(processed_image_path))[0] if processed_image_path else "processed_image"
        os.makedirs("output_results_final", exist_ok=True)
        out_path = os.path.join("output_results_final", f"{name}_ocr_detailed.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"✅ OCR detailed saved: {out_path}")

    return out

# Compatibility wrapper (old name)
def ocr_and_optional_classify(processed_image_path: Optional[str] = None, processed_array = None,
                             bill_type: Optional[str] = None, save_json: bool = True) -> Dict[str, Any]:
    return ocr_and_classify_full(processed_image_path=processed_image_path, processed_array=processed_array,
                                 bill_type=bill_type, save_json=save_json)

# CLI test
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OCR + fields + expense detect")
    parser.add_argument("image", help="processed image path (Pha3 or Pha2 for TCB)")
    parser.add_argument("--bill-type", choices=["momo","techcombank","paper"], help="bill type")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    print("Processing:", args.image)
    res = ocr_and_classify_full(processed_image_path=args.image, bill_type=args.bill_type, save_json=args.save)
    print("\nTop OCR lines:")
    for i, it in enumerate(res["easyocr_results"][:8]):
        print(f"{i+1}. [{it['conf']:.2f}] {it['text']}")
    print("\nFields:", res["fields"])
    print("Transaction type:", res["transaction_type"])
    print("Expense category:", res["expense_category"])
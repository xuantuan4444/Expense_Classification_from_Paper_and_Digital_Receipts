import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
import re
import ssl
import urllib3

ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests
from functools import wraps
original_request = requests.Session.request

@wraps(original_request)
def patched_request(self, *args, **kwargs):
    kwargs.setdefault('verify', False)
    return original_request(self, *args, **kwargs)

requests.Session.request = patched_request

class ReceiptPipeline:
    def __init__(self, yolo_weight_path='my_train_yolo/my_train2/weights/best.pt', device='cpu'):
        print("Đang khởi tạo các mô hình AI...")
        self.detect_model = YOLO(yolo_weight_path)
        self.detect_model.to(device) 
        
        config = Cfg.load_config_from_name('vgg_transformer')
        config['weights'] = 'https://vocr.vn/data/vietocr/vgg_transformer.pth'
        config['cnn']['pretrained'] = False
        config['device'] = device 
        config['predictor']['beamsearch'] = False 
        self.ocr_model = Predictor(config)
        
        self.class_names = {0: 'SELLER', 1: 'TIMESTAMP', 2: 'TOTAL_COST'}
        
        # Từ điển mỏ neo 
        self.anchor_keywords = ["coffee", "cafe", "trà", "tea", "mart", "siêu thị", "bách hóa", "store", "shop", "box"]
        print("✅ Hệ thống đã sẵn sàng!")

    def load_image(self, image_path):
        try:
            img_pil = Image.open(image_path)
            img_pil = ImageOps.exif_transpose(img_pil) 
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except: return None

    def rotate_frame(self, image, angle):
        if angle == 0: return image
        if angle == 90: return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if angle == -90: return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if angle == 180: return cv2.rotate(image, cv2.ROTATE_180)
        return image

    def rotate_image(self, image, angle):
        (h, w) = image.shape[:2]
        (cX, cY) = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        nW = int((h * sin) + (w * cos))
        nH = int((h * cos) + (w * sin))
        M[0, 2] += (nW / 2) - cX
        M[1, 2] += (nH / 2) - cY
        return cv2.warpAffine(image, M, (nW, nH), borderValue=(255, 255, 255))

    def deskew_hough(self, image):
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
            if lines is None: return image, 0
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1: continue
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if -45 < angle < 45: angles.append(angle)
            if not angles: return image, 0
            median_angle = np.median(angles)
            if abs(median_angle) < 0.5: return image, 0
            return self.rotate_image(image, median_angle), median_angle
        except: return image, 0

    def deskew_min_area(self, image):
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.bitwise_not(gray)
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) < 10: return image, 0
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45: angle = -(90 + angle)
            else: angle = -angle
            if abs(angle) < 0.5: return image, 0
            return self.rotate_image(image, angle), angle
        except: return image, 0
        
        
    # def enhance_image(self, img):
    #     """
    #     Otsu
    #     """
    #     try:
    #         if len(img.shape) == 3:
    #             gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #         else:
    #             gray = img

    #         h, w = gray.shape
    #         scale = 2.0 
    #         if h < 40: scale = 3.0 
    #         gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    #         kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    #         gray = cv2.filter2D(gray, -1, kernel_sharpen)

    #         _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    #         binary = cv2.copyMakeBorder(binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    #         return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

    #     except Exception as e:
    #         return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    def enhance_image(self, img):
        """
        Adaptive Threshold 
        """
        try:
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img

            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            h, w = gray.shape
            scale = 2.0 
            if h < 40: 
                scale = 3.0 
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            gray = cv2.filter2D(gray, -1, kernel_sharpen)

            binary = cv2.adaptiveThreshold(
                gray, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 
                19, 8
            )

            kernel_vertical = np.ones((2, 1), np.uint8) 
            binary = cv2.erode(binary, kernel_vertical, iterations=1)

            binary = cv2.copyMakeBorder(binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

        except Exception as e:
            return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


    def normalize_date(self, text):
        """
        Hàm chuẩn hóa ngày tháng thông minh hơn.
        Ưu tiên tìm pattern dd/mm/yyyy trước, sau đó mới đến ddmmyyyy.
        """
        # Tìm pattern chuẩn có dấu phân cách (dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy)
        # Regex giải thích:
        # \b: Bắt đầu từ ranh giới từ (tránh bắt số giữa chừng)
        # (\d{1,2}): Ngày (1 hoặc 2 chữ số)
        # [/\-\.]: Dấu phân cách (/ hoặc - hoặc .)
        # (\d{1,2}): Tháng
        # [/\-\.]: Dấu phân cách
        # (\d{4}|\d{2}): Năm (4 số hoặc 2 số)
        pattern_std = r'\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4}|\d{2})\b'
        match = re.search(pattern_std, text)
        
        if match:
            day, month, year = match.groups()
            # Chuẩn hóa năm 2 số (vd: 23 -> 2023)
            if len(year) == 2: year = "20" + year
            # Chuẩn hóa ngày tháng (vd: 1 -> 01)
            return f"{int(day):02d}/{int(month):02d}/{year}"

        # Nếu không tìm thấy pattern chuẩn, mới thử tìm chuỗi số liền (ddMMyyyy)
        # Chỉ lấy 8 số đầu tiên tìm thấy
        clean_digits = re.sub(r'[^\d]', '', text)
        match_8 = re.search(r'(\d{2})(\d{2})(\d{4})', clean_digits)
        
        if match_8:
            return f"{match_8.group(1)}/{match_8.group(2)}/{match_8.group(3)}"
            
        return text 

    def clean_text_result(self, label, text):
        text = text.strip()
        if label == 'TOTAL_COST':
            digits = re.sub(r'[^\d]', '', text)
            return int(digits) if digits else 0
            
        elif label == 'SELLER':
            return text.upper()
            
        elif label == 'TIMESTAMP':
            return self.normalize_date(text)
            
        return text

    def evaluate_ocr_quality(self, text, label):
        text = text.strip().lower()
        if len(text) < 2: return 0 
        if not any(c.isalnum() for c in text): return 0

        score = 0.5
        if label == 'SELLER':
            if len(text) < 3: return 0
            for kw in self.anchor_keywords:
                if kw in text:
                    score += 5.0
                    break
            if any(v in text for v in 'ueoaiy'): score += 0.5

        elif label == 'TOTAL_COST':
            num_digits = sum(c.isdigit() for c in text)
            if num_digits < 3: return 0 
            score += 2.0 
            if re.search(r'\d+[\.,]\d+', text): score += 3.0

        elif label == 'TIMESTAMP':
            if not re.search(r'\d', text):
                return 0 
            if re.search(r'\d{1,2}[/-]\d{1,2}', text): score += 3.0

            if re.search(r'\d{6,}', text): score += 2.0
            
        return score

    def process(self, image_path):
        original_frame = self.load_image(image_path)
        if original_frame is None:
            print("❌ Không tìm thấy ảnh!")
            return None

        candidates = []
        candidates.append({"image": original_frame, "desc": "Gốc (0 độ)"})
        candidates.append({"image": self.rotate_frame(original_frame, 90), "desc": "Xoay 90"})
        candidates.append({"image": self.rotate_frame(original_frame, -90), "desc": "Xoay -90"})
        candidates.append({"image": self.rotate_frame(original_frame, 180), "desc": "Xoay 180"})
        
        img_h, ang_h = self.deskew_hough(original_frame)
        if abs(ang_h) > 1: candidates.append({"image": img_h, "desc": f"Auto Hough ({ang_h:.1f})"})
        
        img_b, ang_b = self.deskew_min_area(original_frame)
        if abs(ang_b) > 1 and abs(ang_b - ang_h) > 2: 
            candidates.append({"image": img_b, "desc": f"Auto Blob ({ang_b:.1f})"})

        manual_sweep = [-30, -15, 15, 30] 
        for ang in manual_sweep:
            candidates.append({"image": self.rotate_image(original_frame, ang), "desc": f"Manual {ang}"})

        best_score = -1
        best_candidate = None 

        print(f"Đang kiểm tra {len(candidates)} góc độ...")

        for cand in candidates:
            frame = cand['image']
            results = self.detect_model(frame, verbose=False)[0]
            cand_score = 0
            box_results = [] 
            
            for box in results.boxes:
                conf = float(box.conf[0])
                if conf < 0.4: continue 
                
                cls_id = int(box.cls[0])
                label = self.class_names.get(cls_id)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0: continue
                
                pil_input = self.enhance_image(crop)
                ocr_text = self.ocr_model.predict(pil_input)
                
                # Chấm điểm chất lượng OCR
                ocr_quality = self.evaluate_ocr_quality(ocr_text, label)
                item_score = conf * ocr_quality
                cand_score += item_score
                
                box_results.append({
                    'label': label,
                    'text': ocr_text,
                    'score': item_score, # Dùng điểm đã nhân quality
                    'conf': conf
                })

            if cand_score > best_score:
                best_score = cand_score
                best_candidate = {'desc': cand['desc'], 'boxes': box_results}

        if best_score <= 0.5: 
            print("Không đọc được thông tin hợp lệ.")
            return {"SELLER": "Unknown", "TOTAL_COST": 0, "TIMESTAMP": ""}

        print(f"CHỐT PHƯƠNG ÁN: {best_candidate['desc']} (Score: {best_score:.2f})")

        # --- TỔNG HỢP KẾT QUẢ ---
        final_data = {"SELLER": "Unknown", "TOTAL_COST": 0, "TIMESTAMP": ""}
        
        sorted_boxes = sorted(best_candidate['boxes'], key=lambda x: x['score'], reverse=True)

        for item in sorted_boxes:
            label = item['label']
            raw_text = item['text']
            
            # Nếu điểm chất lượng bằng 0 (ví dụ: Timestamp mà không có số), bỏ qua luôn
            if item['score'] == 0:
                print(f"🗑️ Bỏ qua rác: {label} - '{raw_text}'")
                continue

            clean_val = self.clean_text_result(label, raw_text)
            print(f"👉 Detect: {label} | Raw: '{raw_text}' -> Clean: {clean_val}")

            if label == 'TOTAL_COST':
                if clean_val > final_data['TOTAL_COST']:
                    final_data['TOTAL_COST'] = clean_val
            
            elif label == 'SELLER':
                if final_data['SELLER'] == "Unknown":
                    final_data['SELLER'] = clean_val
            
            elif label == 'TIMESTAMP':
                # Ưu tiên chuỗi nào chứa định dạng ngày chuẩn (/) hơn là chuỗi dài
                current_ts = final_data['TIMESTAMP']
                # Nếu chuỗi mới có dấu / hoặc - mà chuỗi cũ không có -> Lấy chuỗi mới
                has_sep_new = bool(re.search(r'[/-]', str(clean_val)))
                has_sep_old = bool(re.search(r'[/-]', str(current_ts)))
                
                if has_sep_new and not has_sep_old:
                    final_data['TIMESTAMP'] = clean_val
                elif len(str(clean_val)) > len(str(current_ts)) and not has_sep_old:
                    final_data['TIMESTAMP'] = clean_val

        return final_data

if __name__ == "__main__":
    MODEL_PATH = 'my_train_yolo/my_train2/weights/best.pt'
    TEST_IMAGE = 'lodat.jpg'  
    
    try:
        pipeline = ReceiptPipeline(yolo_weight_path=MODEL_PATH)
        result = pipeline.process(TEST_IMAGE)
        print("\n--- KẾT QUẢ ---")
        print(result)
    except Exception as e:
        print(f"Lỗi: {e}")
        
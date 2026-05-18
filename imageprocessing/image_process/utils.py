import cv2
import numpy as np
import os
import easyocr

TEMPLATES_DIR = 'imageprocessing/image_process/templates' 

# Khởi tạo EasyOCR Reader dùng cho việc phát hiện vùng chữ (Detection)
# Chúng ta khởi tạo 1 lần ở đây để dùng chung
print("⏳ Đang khởi tạo EasyOCR Detector trong utils...")
try:
    # gpu=False để chạy an toàn
    detect_reader = easyocr.Reader(['vi', 'en'], gpu=False) 
    print("✅ Đã khởi tạo EasyOCR Detector thành công!")
except Exception as e:
    print(f"⚠️ Lỗi khởi tạo EasyOCR: {e}")
    detect_reader = None

def find_template_location(image, template_name, threshold=0.7):
    """Template Matching để tìm vị trí logo/header."""
    template_path = os.path.join(TEMPLATES_DIR, template_name)
    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        return None
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Xử lý shape: grayscale đã có sẵn, không cần convert
    if len(template.shape) == 3:
        h, w, _ = template.shape
    else:
        h, w = template.shape
    result = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if max_val >= threshold:
        x, y = max_loc
        return (x, y, w, h)
    else:
        return None

def clean_background_with_easyocr(img, bill_type=None):
    """
    Pha 3: Làm sạch nền bằng EasyOCR detection.
    - Phát hiện vùng chữ bằng EasyOCR
    - Tạo mask của các vùng chữ
    - Giữ chữ, xóa nền
    
    bill_type: 'techcombank' -> padding lớn để bao gồm dấu "-"
               'momo'/'paper' -> padding nhỏ
    """
    if detect_reader is None:
        return img

    try:
        horizontal_list, free_list = detect_reader.detect(img)
        
        mask = np.zeros_like(img, dtype=np.uint8)

        # Techcombank: padding lớn để bao gồm dấu "-"
        padding = 20 if bill_type == 'techcombank' else 5
        
        # Xử lý horizontal_list (chữ nằm ngang)
        for box in horizontal_list[0]:
            x_min, x_max, y_min, y_max = [int(val) for val in box]
           
            x_min = max(0, x_min - padding)
            x_max = min(img.shape[1], x_max + padding)
            y_min = max(0, y_min - padding)
            y_max = min(img.shape[0], y_max + padding)
            
            points = np.array([[x_min, y_min], [x_max, y_min], 
                               [x_max, y_max], [x_min, y_max]], dtype=np.int32)
            cv2.fillConvexPoly(mask, points, (255, 255, 255))

        # Xử lý free_list (chữ tự do)
        for box in free_list[0]:
            points = np.array(box, dtype=np.int32)
            cv2.fillConvexPoly(mask, points, (255, 255, 255))

        # Dilate mask để expand vùng chữ (bao gồm ký tự nhỏ)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (padding, padding))
        mask = cv2.dilate(mask, kernel, iterations=1)

        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_img = cv2.bilateralFilter(gray_img, 9, 75, 75)
        
        # Tạo nền trắng, giữ chữ từ ảnh gốc
        final_result = np.ones_like(gray_img) * 255
        final_result[mask_gray > 0] = gray_img[mask_gray > 0]

        return final_result

    except Exception as e:
        print(f"Lỗi khi chạy EasyOCR Detect: {e}")
        return img

def enhance_and_clean(img, mode='grayscale', bill_type=None):
    """
    Pipeline xử lý ảnh 2 pha:
    
    Pha 2 (mode='grayscale'): TĂNG CƯỜNG ẢNH
    - Bilateral filter: denoise
    - CLAHE: tăng cường độ tương phản
    - Trả về grayscale image
    
    Pha 3 (mode='binary'): LÀM SẠCH NỀN (với EasyOCR)
    - Phát hiện vùng chữ bằng EasyOCR detection
    - Tạo mask vùng chữ
    - Giữ chữ, xóa nền (nền trắng)
    - Áp dụng padding khác nhau theo bill_type
    
    :param img: input BGR image
    :param mode: 'grayscale' (Pha 2) hoặc 'binary' (Pha 3)
    :param bill_type: 'momo'/'techcombank'/'paper' (ảnh hưởng tới padding Pha 3)
    :return: processed image (grayscale)
    """
    if img is None or img.size == 0:
        return None

    # --- PHA 2: TĂNG CƯỜNG ẢNH (ENHANCEMENT) ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 5, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    if mode == 'grayscale':
        return enhanced

    # --- PHA 3: LÀM SẠCH NỀN (với EasyOCR detection) ---
    clean_img = clean_background_with_easyocr(img, bill_type=bill_type)
    
    return clean_img
import cv2

# Đảm bảo bạn có file này trong thư mục templates/
TCB_HEADER_TEMPLATE = 'techcombank_upper.png' 

def crop_bidv_fullscreen_ratio(img):
    """
    Fallback an toàn: Cắt xén theo tỷ lệ (7% trên, 14% dưới).
    Được dùng làm fallback nếu contour thất bại.
    """
    if img is None:
        return None
        
    height, width = img.shape[:2]
    
    # Tỷ lệ cắt xén mặc định an toàn cho các app banking
    top_crop_h = int(height * 0.07) 
    bottom_crop_h = int(height * 0.86) # Giữ lại đến 86% chiều cao
    
    # Đảm bảo tọa độ hợp lệ
    if top_crop_h >= bottom_crop_h:
        return img
        
    return img[top_crop_h:bottom_crop_h, 0:width]

def crop_bank_popup_contour(img):
    """
    Cắt xén Popup bằng Thresholding và Contour (Crop hết phần đen).
    Chiến lược: Tách nền sáng (popup) khỏi nền tối (overlay mờ).
    """
    if img is None:
        return None

    height, width = img.shape[:2]
    
    # 1. Thresholding: Tách nền sáng (popup) khỏi nền tối
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Ngưỡng cố định cao (220) để bắt vùng trắng sáng của popup
    _, binary = cv2.threshold(gray_img, 220, 255, cv2.THRESH_BINARY) 
    
    # Dilation nhẹ để làm liền các thành phần trong popup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.dilate(binary, kernel, iterations=1)

    # 2. Tìm Contour
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0
    best_rect = None
    img_area = height * width

    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Chỉ xem xét các vùng lớn (lớn hơn 1/15 diện tích ảnh)
        if area > (img_area / 15): 
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Kiểm tra đặc điểm hình học của Popup:
            # - Chiếm phần lớn chiều rộng (> 70% ảnh)
            # - Tỷ lệ khung hình hợp lý (không quá dẹt)
            if w > width * 0.7: 
                if w * h > max_area:
                    max_area = w * h
                    padding = 10 
                    
                    # Thêm padding và giới hạn trong khung hình
                    best_rect = (
                        max(0, x - padding), 
                        max(0, y - padding), 
                        min(width, w + 2 * padding), 
                        min(height, h + 2 * padding)
                    )

    if best_rect:
        x, y, w, h = best_rect
        cropped_img = img[y:y+h, x:x+w]
        return cropped_img
    
    # FALLBACK: Nếu không tìm thấy contour hợp lệ, dùng cắt theo tỷ lệ
    print("Cảnh báo TCB: Contour Popup thất bại. Dùng Fallback Tỷ lệ.")
    return crop_bidv_fullscreen_ratio(img)


def crop_tcb(img):
    """
    Cắt xén TCB Popup:
    Sử dụng kỹ thuật Contour/Thresholding để loại bỏ nền mờ đen xung quanh.
    """
    if img is None:
        return None
        
    print("-> TCB: Dùng Contour/Thresholding để cắt Popup.")
    
    cropped_img = crop_bank_popup_contour(img)
    
    return cropped_img
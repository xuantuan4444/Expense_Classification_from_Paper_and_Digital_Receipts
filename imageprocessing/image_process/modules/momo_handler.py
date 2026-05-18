from utils import find_template_location 

MOMO_HEADER_TEMPLATE = 'momo/momo_upper.png' 
MOMO_FOOTER_TEMPLATE = 'momo/momo_lower.png'

def crop_momo(img):
    """Cắt xén MoMo Fullscreen bằng Template Matching."""
    height, width, _ = img.shape
    
    # --- 1. TÌM RANH GIỚI TRÊN (Y Start) ---
    header_match = find_template_location(img, MOMO_HEADER_TEMPLATE, threshold=0.4)
    
    if header_match:
        x1, y1, w_h, h_h = header_match
        # Bắt đầu cắt từ rìa dưới của template header (y1 + h_h), 
        # thêm padding 10px xuống dưới để bao gồm tiêu đề "Chi tiết giao dịch"
        Y_START = y1 + h_h + 10
        Y_START = max(0, Y_START)
    else:
        # Fallback an toàn (7% top)
        Y_START = int(height * 0.07)
        print("Cảnh báo MoMo: Không tìm thấy Header Template. Dùng fallback 7%.")

    # --- 2. TÌM RANH GIỚI DƯỚI (Y End) ---
    footer_match = find_template_location(img, MOMO_FOOTER_TEMPLATE, threshold=0.4)
    
    if footer_match:
        x2, y2, w_f, h_f = footer_match
        # Kết thúc cắt ngay trên nút footer (y2)
        Y_END = y2 - 5 
    else:
        # Fallback an toàn (8% bottom)
        Y_END = int(height * 0.92)
        print("Cảnh báo MoMo: Không tìm thấy Footer Template. Dùng fallback 92%.")

    # --- 3. CẮT ẢNH ---
    cropped_img = img[Y_START : Y_END, 0 : width]
    return cropped_img
import cv2
import os
import numpy as np
import tensorflow as tf

from utils import enhance_and_clean 

from imageprocessing.image_process.modules.momo_handler import crop_momo 
from imageprocessing.image_process.modules.techcombank_handler import crop_tcb


MODELS_DIR = 'imageprocessing/image_process/saved_models'
MODEL_NAME = 'DenseNet121'
CLASS_NAMES = ['momo', 'paper', 'techcombank']  # Thứ tự lớp theo alphabet tương ứng lúc train

# Load mô hình DenseNet121 
print(f"⏳ Đang tải mô hình {MODEL_NAME}...")
try:
    model_path = os.path.join(MODELS_DIR, f"{MODEL_NAME}_best.keras")
    classification_model = tf.keras.models.load_model(model_path)
    print(f"✅ Đã tải mô hình {MODEL_NAME} thành công!")
except Exception as e:
    print(f"❌ Lỗi tải mô hình: {e}")
    classification_model = None


def classify_bill_from_bgr(img_bgr):
    """
    Phân loại ảnh dựa trên numpy BGR image (cv2.imread).
    Trả về: 'momo', 'paper', 'techcombank' hoặc 'unknown'
    """
    if classification_model is None:
        print("⚠️ Mô hình chưa được tải. Trả về 'unknown'.")
        return 'unknown'

    if img_bgr is None:
        return 'unknown'

    try:
        # Convert BGR -> RGB, resize, normalize
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_array = img_resized.astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = classification_model.predict(img_array, verbose=0)
        idx = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))
        predicted = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else 'unknown'
        print(f"🤖 Predicted: {predicted} ({confidence*100:.2f}%)")
        return predicted
    except Exception as e:
        print(f"❌ Lỗi khi phân loại từ mảng ảnh: {e}")
        return 'unknown'

def classify_bill_by_model(image_path):
    """
    Phân loại dựa trên đường dẫn ảnh (tương thích cũ).
    Gọi classify_bill_from_bgr để tránh duplication logic.
    """
    img = cv2.imread(image_path)
    return classify_bill_from_bgr(img)

# ==========================================
# full_preprocess_pipeline (có thể nhận precomputed_bill_type)
# ==========================================
def full_preprocess_pipeline(image_path, debug_mode='crop', precomputed_bill_type=None):
    """
    Pipeline xử lý ảnh: nếu `precomputed_bill_type` có giá trị thì không phân loại lại.
    debug_mode: 'crop'|'grayscale'|'binary'
    Trả về: ảnh đã xử lý (numpy array)
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Lỗi: Không thể đọc ảnh từ {image_path}")
        return None

    # Dùng kết quả đã có nếu được truyền vào, nếu không thì phân loại
    if precomputed_bill_type is None:
        bill_type = classify_bill_from_bgr(img)
    else:
        bill_type = precomputed_bill_type

    cropped_img = None

    # Pha 1: crop dựa trên bill_type
    if bill_type == 'momo':
        cropped_img = crop_momo(img)
    elif bill_type == 'techcombank':
        cropped_img = crop_tcb(img)
    elif bill_type == 'paper':
        cropped_img = img.copy()
    else:
        print("⚠️ Loại hóa đơn không xác định, trả về ảnh gốc.")
        return img

    # Nếu chỉ debug crop
    if debug_mode == 'crop':
        return cropped_img

    # Áp dụng Pha 2/Pha 3
    return enhance_and_clean(cropped_img, mode=debug_mode)

# ==========================================
# Wrapper: đọc 1 lần, phân loại 1 lần, chạy cả 3 pha (không phân loại lại)
# ==========================================
def process_image_all_phases(image_path, output_dir="output_images", basename_override=None):
    """
    Đọc ảnh 1 lần, phân loại 1 lần, chạy Pha1 (crop), Pha2 (grayscale), Pha3 (binary).
    Lưu các file vào output_dir.
    
    Trả về dict:
    {
      "bill_type": str,
      "p1_path": str,
      "p2_path": str,
      "p3_path": str,
      "clean_array": numpy array (Pha 3 image)
    }
    """
    if not os.path.exists(image_path):
        print(f"⚠️ File không tồn tại: {image_path}")
        return None

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Không thể đọc ảnh: {image_path}")
        return None

    filename = basename_override if basename_override else os.path.basename(image_path)
    
    # 1 lần phân loại từ mảng ảnh
    bill_type = classify_bill_from_bgr(img)

    # Pha 1: crop (dùng bill_type)
    cropped = full_preprocess_pipeline(image_path, debug_mode='crop', precomputed_bill_type=bill_type)
    out1 = None
    if cropped is not None:
        out1 = os.path.join(output_dir, f"P1_CROP_{filename}")
        cv2.imwrite(out1, cropped)
        print(f"✅ Pha 1 saved: {out1}")
    else:
        print("❌ Pha 1 failed.")
        return None

    # Pha 2: enhancement (grayscale)
    enhanced = None
    out2 = None
    if cropped is not None:
        enhanced = enhance_and_clean(cropped, mode='grayscale')
        if enhanced is not None:
            out2 = os.path.join(output_dir, f"P2_ENHANCED_{filename}")
            cv2.imwrite(out2, enhanced)
            print(f"✅ Pha 2 saved: {out2}")
        else:
            print("❌ Pha 2 failed.")
    else:
        print("⚠️ Bỏ Pha 2 vì crop thất bại.")

    # Pha 3: binary/clean
    clean = None
    out3 = None
    if cropped is not None:
        clean = enhance_and_clean(cropped, mode='binary')
        if clean is not None:
            out3 = os.path.join(output_dir, f"P3_CLEAN_{filename}")
            cv2.imwrite(out3, clean)
            print(f"✅ Pha 3 saved: {out3}")
        else:
            print("❌ Pha 3 failed.")

    return {
        "bill_type": bill_type,
        "p1_path": out1,
        "p2_path": out2,
        "p3_path": out3,
        "clean_array": clean
    }

# ==========================================
# CLI / Runner đơn giản để test
# ==========================================
if __name__ == '__main__':
    image_files = [
        "test_images/momo_full_spend.jpg",
        "test_images/momo2_full_spend.jpg", 
        "test_images/tech_pop_get.jpg",
        "test_images/tech_pop_spend.jpg",
        "test_images/momo_nhantien_cln.jpg",
    ]

    OUTPUT_DIR = "output_images"
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    for file in image_files:
        print("\n" + "="*60)
        print(f"Processing: {file}")
        print("="*60)
        result = process_image_all_phases(file, output_dir=OUTPUT_DIR)
        if result:
            print(f"Bill type: {result['bill_type']}")
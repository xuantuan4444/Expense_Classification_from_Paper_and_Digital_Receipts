import os
import json
from preprocess_main import process_image_all_phases
from ocr_runner import run_easyocr_on_array, run_easyocr_on_path
from ocr_runner import ocr_and_classify_full

def run_full_pipeline_debug(image_path: str) -> dict:
    """
    Chạy pipeline tới bước OCR + trích xuất fields và in ra terminal.
    Không chạy phân loại chi tiêu.
    """
    if not os.path.exists(image_path):
        print(f"❌ File không tồn tại: {image_path}")
        return None

    print("\n" + "="*70)
    print(f"🚀 PIPELINE (DEBUG OCR): {os.path.basename(image_path)}")
    print("="*70)

    # BƯỚC 1: PREPROCESS (crop -> enhance -> clean)
    print("\n[1/2] Preprocessing (crop -> enhance -> clean)...")
    preprocess_result = process_image_all_phases(image_path, output_dir="output_images")
    if not preprocess_result or preprocess_result.get("clean_array") is None:
        print("❌ Preprocess failed or returned no clean image.")
        return None

    bill_type = preprocess_result.get("bill_type")
    p1 = preprocess_result.get("p1_path")
    p2 = preprocess_result.get("p2_path")
    p3 = preprocess_result.get("p3_path")
    clean_array = preprocess_result.get("clean_array")

    print(f"Bill type: {bill_type}")
    print(f"P1 (crop):     {p1}")
    print(f"P2 (enhanced): {p2}")
    print(f"P3 (clean):    {p3}")

    # BƯỚC 2: OCR trên clean_array (dùng array nếu có)
    print("\n[2/2] Running OCR and extracting fields...")
    try:
        if clean_array is not None:
            easyocr_results = run_easyocr_on_array(clean_array)
        elif p3:
            easyocr_results = run_easyocr_on_path(p3)
        else:
            print("❌ No image available for OCR.")
            return None
    except Exception as e:
        print("❌ Error running EasyOCR:", e)
        return None

    # In top OCR lines (debug)
    print("\n--- OCR Detected Lines (top 20) ---")
    for i, r in enumerate(easyocr_results):
        bbox = r.get("bbox")
        text = r.get("text")
        conf = r.get("conf")
        print(f"{i+1:02d}. [{conf:.2f}] {text}    bbox={bbox}")

    # Trích fields từ OCR results (dùng bill_type để hỗ trợ)
    image_shape = clean_array.shape[:2] if clean_array is not None else None
    
    result = ocr_and_classify_full(processed_array=clean_array, bill_type=bill_type, save_json=False)
    fields = result["fields"]
    transaction_type = result["transaction_type"]
    expense_category = result.get("expense_category")

    print("\n--- Extracted Fields ---")
    print(json.dumps(fields, ensure_ascii=False, indent=2))
    print(f"\nExpense category: {expense_category}")

    print("\n✅ DEBUG OCR PIPELINE COMPLETED (stopped before expense classification).")
    print("="*70)

    return {
        "bill_type": bill_type,
        "p1_path": p1,
        "p2_path": p2,
        "p3_path": p3,
        "easyocr_results_count": len(easyocr_results),
        "fields": fields,
        "expense_category": expense_category
    }

def batch_process_images_debug(image_dir: str = "test_images"):
    """Chạy debug OCR cho tất cả ảnh trong folder."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    image_files = [f for f in os.listdir(image_dir) 
                   if os.path.splitext(f)[1] in image_extensions]
    
    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return

    print(f"\n📁 Found {len(image_files)} images. Running debug OCR on each...\n")

    for idx, filename in enumerate(image_files, 1):
        try:
            print(f"\n>>> [{idx}/{len(image_files)}] {filename}")
            image_path = os.path.join(image_dir, filename)
            run_full_pipeline_debug(image_path)
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Debug OCR pipeline (stop after extraction)")
    parser.add_argument("image", nargs='?', help="Image path or directory")
    parser.add_argument("--batch", action="store_true", help="Process all images in directory")
    
    args = parser.parse_args()

    if not args.image:
        args.image = "test_images"
        args.batch = True

    if args.batch:
        batch_process_images_debug(args.image)
    else:
        run_full_pipeline_debug(args.image)
import streamlit as st
import os
import sys
import pandas as pd
import glob
import plotly.express as px
import warnings
import tkinter as tk
from tkinter import filedialog
from transformers import pipeline
import joblib
import torch

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'imageprocessing', 'image_process'))

try:
    from database import ExpenseManager
    # Module Bill Giấy
    from yolo_vietocr2 import ReceiptPipeline
    
    # Module Bill Điện tử & Phân loại
    from imageprocessing.image_process.preprocess_main import classify_bill_by_model
    from imageprocessing.image_process.main_billdientu import run_full_pipeline_debug

except ImportError as e:
    st.error(f"Lỗi Import: {e}")
    st.info("Hãy đảm bảo cấu trúc thư mục sđúng: folder nằm cùng cấp với app.py")
    st.stop()

YOLO_PATH = os.path.join(BASE_DIR, 'my_train_yolo', 'my_train2', 'weights', 'best.pt')
DB_FILE = os.path.join(BASE_DIR, 'expense_history.csv')
COLOR_MAP = {
    'Ăn uống': '#E74C3C',      
    'Giải trí': '#9B59B6',     
    'Mua sắm': '#F39C12',      
    'Hóa đơn': '#3498DB',     
    'Di chuyển': '#1ABC9C',   
    'Khác': '#95A5A6',         
    'income': '#2ECC71'        
}

def select_folder():
    try:
        root = tk.Tk()
        root.withdraw() 
        root.wm_attributes('-topmost', 1) 
        folder_path = filedialog.askdirectory(master=root)
        root.destroy()
        return folder_path
    except:
        return None

# --- KHỞI TẠO HỆ THỐNG (CACHE) ---
@st.cache_resource
def load_system():
    
    if not os.path.exists(YOLO_PATH):
        return None, None, None, None
        
    paper_pipeline = ReceiptPipeline(yolo_weight_path=YOLO_PATH)
    
    print("Đang load DistilBERT classifier...")
    try:
        device = -1 
        expense_clf = pipeline(
            "text-classification",
            model= os.path.join(BASE_DIR, 'final_bill_model'),
            tokenizer= os.path.join(BASE_DIR, 'final_bill_model'),
            framework="pt",
            device=device
        )
        label_encoder = os.path.join(BASE_DIR, 'label_encoder.pkl')
        print("Đã load DistilBERT classifier thành công!")
    except Exception as e:
        print(f"Lỗi load DistilBERT: {e}")
        expense_clf = None
        label_encoder = None

    db = ExpenseManager(db_file=DB_FILE)
    return paper_pipeline, expense_clf, label_encoder, db

paper_pipeline, expense_clf, label_encoder, db = load_system()

if not paper_pipeline:
    st.error(f"Không tìm thấy file YOLO weights tại: {YOLO_PATH}")
    st.stop()


def classify_expense_from_text(merchant: str, note: str = "") -> str:
    """
    Phân loại chi tiêu bằng DistilBERT pipeline.
    """
    if expense_clf is None or label_encoder is None:
        return "Khác"
    
    input_text = f"{merchant} {note}".strip() if note else merchant.strip()
    
    if not input_text or input_text == "Unknown":
        return "Khác"
    
    try:
        pred = expense_clf(input_text)[0]
        label = pred['label']
        
        # Xử lý LABEL_0, LABEL_1, ...
        if label.startswith("LABEL_"):
            label_id = int(label.replace("LABEL_", ""))
            category = label_encoder.inverse_transform([label_id])[0]
        else:
            category = label  # Đã là tên class
        
        return category
    except Exception as e:
        print(f"Lỗi khi predict với DistilBERT: {e}")
        return "Khác"

# --- GIAO DIỆN STREAMLIT ---
st.set_page_config(page_title="Quản lý Chi tiêu AI", page_icon="💰", layout="wide")

st.title("Hệ thống Quản lý Chi tiêu Thông minh")

with st.sidebar:
    st.header("⚙️ Cài đặt")
    if st.button("🗑️ Xóa Dữ liệu cũ (Reset)"):
        db.reset_database()
        st.toast("Đã xóa sạch dữ liệu cũ!", icon="✅")

# --- TẠO TABS ---
tab1, tab2 = st.tabs(["⚡ QUÉT HÓA ĐƠN", "📊 BÁO CÁO THỐNG KÊ"])

# ==========================================
# TAB 1: XỬ LÝ HÓA ĐƠN
# ==========================================
with tab1:
    st.subheader("1. Chọn nguồn ảnh")
    
    col1, col2 = st.columns([1, 3])
    
    if 'folder_path' not in st.session_state:
        st.session_state.folder_path = ""

    with col1:
        if st.button("📂 Chọn Thư mục từ máy tính"):
            selected = select_folder()
            if selected:
                st.session_state.folder_path = selected
    
    with col2:
        folder_path = st.text_input("Đường dẫn:", value=st.session_state.folder_path, label_visibility="collapsed", placeholder="Chưa chọn thư mục...")

    st.subheader("2. Bắt đầu xử lý")
    
    start_btn = st.button("CHẠY", type="primary", use_container_width=True)

    # --- LOGIC XỬ LÝ CHÍNH ---
    if start_btn:
        if not folder_path or not os.path.exists(folder_path):
            st.error("❌ Vui lòng chọn một thư mục hợp lệ trước!")
        else:
            db.reset_database()
            
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
                image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            image_files = sorted(list(set(image_files)))

            if not image_files:
                st.warning("⚠️ Thư mục trống! Không tìm thấy ảnh nào.")
            else:
                st.info(f"🔎 Tìm thấy {len(image_files)} ảnh. Đang xử lý...")
                
                progress_bar = st.progress(0)
                status_box = st.empty()
                results = []
                
                for idx, img_path in enumerate(image_files):
                    file_name = os.path.basename(img_path)
                    status_box.info(f"[{idx+1}/{len(image_files)}] Đang xử lý: **{file_name}**")
                    
                    try:
                        # --- A. ROUTER (PHÂN LOẠI ẢNH) ---
                        bill_type = classify_bill_by_model(img_path)
                        
                        extracted_info = {
                            "File": file_name,
                            "Type": bill_type,
                            "Seller": "Unknown",
                            "Amount": 0, 
                            "Date": "Unknown Date",
                            "Category": "Khác"
                        }

                        # --- B. DISPATCHER (CHUYỂN HƯỚNG XỬ LÝ) ---
                        
                        # === NHÁNH 1: BILL GIẤY ===
                        if bill_type == 'paper':
                            raw_data = paper_pipeline.process(img_path)
                            if raw_data:
                                extracted_info["Seller"] = raw_data.get('SELLER', 'Unknown')
                                
                                p_amt = raw_data.get('TOTAL_COST', 0)
                                extracted_info["Amount"] = int(p_amt) if p_amt else 0
                                
                                ts = raw_data.get('TIMESTAMP', '')
                                if ts and len(ts) > 5:
                                    # định dạng ngày DD/MM/YYYY
                                    try:
                                        from datetime import datetime as dt
                                        dt.strptime(ts, '%d/%m/%Y')
                                        extracted_info["Date"] = ts
                                    except:
                                        # Nếu parse lỗi -> Unknown Date
                                        extracted_info["Date"] = "Unknown Date"
                                
                                extracted_info["Category"] = classify_expense_from_text(extracted_info["Seller"])

                        # === NHÁNH 2: BILL ĐIỆN TỬ (Momo / TCB) ===
                        elif bill_type in ['momo', 'techcombank']:
                            try:
                                e_result = run_full_pipeline_debug(img_path)
                            except Exception as e:
                                import traceback
                                print(f"\nFULL ERROR TRACE:")
                                traceback.print_exc()
                                extracted_info["Category"] = "Lỗi xử lý"
                                e_result = None
                            if e_result and e_result['fields']:
                                fields = e_result['fields']
                                extracted_info["Seller"] = fields.get('merchant', 'Unknown')
                                
                                raw_amt = fields.get('amount')
                                
                                if raw_amt is None:
                                    extracted_info["Amount"] = 0
                                elif isinstance(raw_amt, (int, float)):
                                    extracted_info["Amount"] = int(raw_amt)
                                elif isinstance(raw_amt, str):
                                    digits = ''.join(filter(str.isdigit, raw_amt))
                                    extracted_info["Amount"] = int(digits) if digits else 0
                                else:
                                    extracted_info["Amount"] = 0
                                
                                date_val = fields.get('date', '')
                                if date_val: extracted_info["Date"] = date_val
                                
                                # Kiểm tra expense_category từ OCR pipeline
                                expense_category = e_result.get('expense_category', '')
                                
                                if expense_category == "income":
                                    extracted_info["Category"] = "income"   
                                else:
                                    merchant = fields.get('merchant', '')
                                    note = fields.get('note', '')
                                    extracted_info["Category"] = classify_expense_from_text(merchant, note)

                        # --- C. LƯU VÀO DB ---
                        # Kiểm tra an toàn: Amount phải là số và > 0 HOẶC có tên Seller
                        amt_check = extracted_info["Amount"]
                        
                        
                        if amt_check is None: 
                            amt_check = 0
                        
                        if amt_check > 0 or extracted_info["Seller"] != "Unknown":
                            db.add_record(
                                extracted_info["Date"], 
                                extracted_info["Seller"], 
                                extracted_info["Category"], 
                                amt_check
                            )
                            results.append(extracted_info)

                    except Exception as e:
                        print(f"❌ Lỗi xử lý file {file_name}: {e}") 

                    # Cập nhật thanh tiến trình
                    progress_bar.progress((idx + 1) / len(image_files))

                status_box.success("✅ Đã hoàn tất! Chuyển sang tab 'BÁO CÁO THỐNG KÊ' để xem kết quả.")
                
                if results:
                    st.dataframe(pd.DataFrame(results), use_container_width=True)
                else:
                    st.warning("Không trích xuất được thông tin hợp lệ từ các ảnh trên.")

# ==========================================
# TAB 2: BÁO CÁO THỐNG KÊ
# ==========================================
with tab2:
    st.header(" Thống kê chi tiêu")
    
    # Chọn tháng để lọc
    col_filter1, col_filter2 = st.columns([3, 1])
    with col_filter1:
        if os.path.exists(DB_FILE):
            df_full = pd.read_csv(DB_FILE)

            df_full['date_parsed'] = pd.to_datetime(df_full['date'], format='%d/%m/%Y', errors='coerce')
            df_full['month_year'] = df_full['date_parsed'].apply(
                lambda x: x.strftime('%m/%Y') if pd.notna(x) else 'Không xác định'
            )
            available_months = sorted(df_full['month_year'].unique().tolist())
            
            # Đưa "Không xác định" xuống cuối
            if 'Không xác định' in available_months:
                available_months.remove('Không xác định')
                available_months.append('Không xác định')
            
            month_options = ['Tất cả các tháng'] + available_months
            selected_month = st.selectbox("📅 Chọn tháng:", month_options)
        else:
            selected_month = 'Tất cả các tháng'
    
    with col_filter2:
        if st.button("🔄 Cập nhật Báo cáo"):
            st.rerun()

    money, percent, total = db.get_statistics()
    daily_df = db.get_daily_stats()

    if total > 0:
        # Filter data theo tháng đã chọn
        if os.path.exists(DB_FILE) and selected_month != 'Tất cả các tháng':
            df_filtered = df_full[df_full['month_year'] == selected_month]
            
            # Tính lại statistics cho tháng đã chọn
            money_filtered = df_filtered.groupby('category')['amount'].sum().to_dict()
            total_filtered = sum(money_filtered.values())
            
            # Tính lại daily_df cho tháng đã chọn
            if not df_filtered.empty:
                daily_pivot = df_filtered.pivot_table(
                    index='date_parsed',
                    columns='category',
                    values='amount',
                    aggfunc='sum',
                    fill_value=0
                )
                daily_df = daily_pivot
            else:
                daily_df = None
        else:
            money_filtered = money
            total_filtered = total
        
        # Tách chi tiêu và thu nhập
        income_total = money_filtered.get('Thu nhập', 0) + money_filtered.get('income', 0)
        expense_total = total_filtered - income_total
        
        col_metric1, col_metric2 = st.columns([1, 1])
        with col_metric1:
            st.metric("💰 Tổng chi tiêu", f"{expense_total:,} VNĐ")
        with col_metric2:
            st.metric("💵 Thu nhập", f"{income_total:,} VNĐ")

        st.markdown("---")
        
        col_chart1, col_chart2 = st.columns([1, 1])
        
        with col_chart1:
            st.subheader("Cơ cấu chi tiêu")
            df_stats = pd.DataFrame(list(money_filtered.items()), columns=['Danh mục', 'Số tiền'])
            
            fig_pie = px.pie(df_stats, 
                           values='Số tiền', 
                           names='Danh mục', 
                           hole=0.4,
                           color='Danh mục',
                           color_discrete_map=COLOR_MAP)
            fig_pie.update_traces(textposition='inside', textinfo='percent')
            st.plotly_chart(fig_pie, use_container_width=True)


        with col_chart2:
            st.subheader("Chi tiêu theo ngày")
            if daily_df is not None and not daily_df.empty:
                daily_df_reset = daily_df.reset_index()
                daily_df_reset['date_str'] = daily_df_reset['date_parsed'].apply(
                    lambda x: "Không xác định" if pd.isna(x) or x.year == 2099 else x.strftime('%d/%m/%Y')
                )
                df_melt = daily_df_reset.melt(id_vars='date_str', value_vars=daily_df.columns, 
                                              var_name='Danh mục', value_name='Số tiền')
                df_melt = df_melt[df_melt['Số tiền'] > 0]
                
                # Sort: Đưa 'Không xác định' xuống cuối
                df_melt['sort_key'] = df_melt['date_str'].apply(lambda x: 1 if x == 'Không xác định' else 0)
                df_melt = df_melt.sort_values(['sort_key', 'date_str']).drop('sort_key', axis=1)
                
                fig_bar = px.bar(df_melt, 
                               x='date_str', 
                               y='Số tiền', 
                               color='Danh mục',
                               color_discrete_map=COLOR_MAP,
                               labels={'date_str': 'Ngày', 'Số tiền': 'VNĐ'})
                st.plotly_chart(fig_bar, use_container_width=True)
        
        st.markdown("### Dữ liệu chi tiết")
        if os.path.exists(DB_FILE):
         
            if selected_month != 'Tất cả các tháng':
                st.dataframe(df_filtered[['date', 'seller', 'category', 'amount']], use_container_width=True)
            else:
                st.dataframe(df_full[['date', 'seller', 'category', 'amount']], use_container_width=True)
            
    else:
        st.info("Chưa có dữ liệu. Vui lòng sang tab 'QUÉT HÓA ĐƠN' để nhập liệu.")
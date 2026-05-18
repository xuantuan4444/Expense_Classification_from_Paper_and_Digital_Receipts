import pandas as pd
import os


class ExpenseManager:
    def __init__(self, db_file="expense_history.csv"):
        self.db_file = db_file
        self.columns = ["date", "seller", "category", "amount"]
        
        if not os.path.exists(self.db_file):
            df = pd.DataFrame(columns=self.columns)
            df.to_csv(self.db_file, index=False, encoding='utf-8-sig')
            print(f"✅ Đã khởi tạo sổ chi tiêu mới: {self.db_file}")
        else:
            print(f"📂 Đã kết nối với sổ chi tiêu: {self.db_file}")

    def reset_database(self):
        """Xóa sạch dữ liệu cũ"""
        try:
            df = pd.DataFrame(columns=self.columns)
            df.to_csv(self.db_file, index=False, encoding='utf-8-sig')
            print(f"♻️  Đã xóa dữ liệu cũ. Sẵn sàng cho phiên mới!")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi reset database: {e}")
            return False

    def add_record(self, date_str, seller, category, amount):
        try:
            df = pd.read_csv(self.db_file)
            new_row = {
                "date": date_str,
                "seller": seller,
                "category": category,
                "amount": amount
            }
            new_df = pd.DataFrame([new_row])
            df = pd.concat([df, new_df], ignore_index=True)
            df.to_csv(self.db_file, index=False, encoding='utf-8-sig')
            print(f"💾 Đã lưu: {seller} - {amount:,} VNĐ ({category})")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi lưu file: {e}")
            return False

    def get_statistics(self):
        if not os.path.exists(self.db_file): return {}, {}, 0
        try:
            df = pd.read_csv(self.db_file)
            if df.empty: return {}, {}, 0

            total_spent = df["amount"].sum()
            if total_spent == 0: return {}, {}, 0

            real_stats = df.groupby("category")["amount"].sum().to_dict()
            
            # Danh sách danh mục 
            target_categories = ["Ăn uống", "Di chuyển", "Mua sắm", "Giải trí", "Hóa đơn", "Khác"]
            
            stats_money = {}
            stats_percent = {}
            
            for cat in target_categories:
                amount = real_stats.get(cat, 0)
                stats_money[cat] = amount
                stats_percent[cat] = (amount / total_spent * 100) if total_spent > 0 else 0.0
            
            for cat in real_stats:
                if cat not in target_categories:
                    stats_money[cat] = real_stats[cat]
                    stats_percent[cat] = (real_stats[cat] / total_spent * 100) if total_spent > 0 else 0

            return stats_money, stats_percent, total_spent
        except Exception as e:
            print(f"⚠️ Lỗi thống kê: {e}")
            return {}, {}, 0

    def get_daily_stats(self):
        """
        Lấy dữ liệu vẽ biểu đồ.
        SỬA LỖI: Ngày lỗi -> Gán vào năm 2099 để tạo cột "Không xác định" riêng biệt.
        """
        if not os.path.exists(self.db_file): return None
        try:
            df = pd.read_csv(self.db_file)
            if df.empty: return None

            # 1. Chuyển đổi sang datetime, lỗi sẽ thành NaT
            df['date_parsed'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
            
            # 2. Xử lý các dòng lỗi ngày (NaT)
            # Gán vào ngày 31/12/2099 để đánh dấu là "Không xác định"
            # (Dùng ngày xa để nó tự động nhảy xuống cuối biểu đồ khi sort)
            unknown_date = pd.Timestamp(2099, 12, 31)
            
            if df['date_parsed'].isnull().any():
                count_err = df['date_parsed'].isnull().sum()
                print(f"⚠️ Có {count_err} hóa đơn lỗi ngày tháng -> Gộp vào cột 'Không xác định'")
                df['date_parsed'] = df['date_parsed'].fillna(unknown_date)

            daily_df = df.pivot_table(
                index='date_parsed', 
                columns='category', 
                values='amount', 
                aggfunc='sum', 
                fill_value=0
            )
            
            daily_df = daily_df.sort_index()
            return daily_df

        except Exception as e:
            print(f"⚠️ Lỗi xử lý dữ liệu biểu đồ: {e}")
            return None

if __name__ == "__main__":
    # Test thử
    db = ExpenseManager()
    db.reset_database()

    db.add_record("01/12/2023", "Highlands", "Ăn uống", 50000)
    db.add_record("Ngày CT", "Bách Hóa Xanh", "Mua sắm", 150000)
    
    print("\n--- Kiểm tra thống kê ---")
    m, p, t = db.get_statistics()
    print(f"Tổng tiền: {t:,} (Phải là 200,000)")
    
    print("\n--- Kiểm tra biểu đồ ---")
    chart_data = db.get_daily_stats()
    print(chart_data)
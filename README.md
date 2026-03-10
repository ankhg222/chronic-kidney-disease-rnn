# Phân Loại Bệnh Thận Mãn Tính Bằng RNN

Notebook chính: `Chronic_Kidney_Disease_RNN.ipynb`

## Tổng quan
Notebook này xây dựng mô hình RNN (LSTM) để phân loại bệnh thận mạn tính (CKD) từ dữ liệu lâm sàng/xét nghiệm trong bộ dữ liệu ARFF.

## Dữ liệu
- Thư mục dữ liệu: `Chronic_Kidney_Disease/`
- File sử dụng: `chronic_kidney_disease_full.arff`
- Số mẫu ban đầu: 400
- Số thuộc tính: 24 + 1 cột mục tiêu (`class`)

## Quy trình xử lý
1. Đọc file ARFF bằng bộ parser "chịu lỗi" (xử lý dòng bẩn, tab, dấu phẩy dư, khoảng trắng dư).
2. Làm sạch dữ liệu:
   - Chuẩn hóa chuỗi (`strip`, `lower`)
   - Đổi `?` thành `NaN`
   - Loại bỏ nhãn `class` không hợp lệ
   - Điền thiếu:
     - Cột số: median
     - Cột phân loại: mode
3. Label encoding cho biến phân loại và biến mục tiêu.
4. Chia train/test theo stratified split.
5. Xây dựng và huấn luyện mô hình LSTM.
6. Đánh giá bằng Accuracy, AUC, Precision, Recall, confusion matrix, classification report.
7. Kiểm tra độ ổn định bằng Stratified 5-fold cross-validation.

## Kiến trúc mô hình
- LSTM(64, return_sequences=True)
- Dropout(0.3)
- LSTM(32)
- Dropout(0.3)
- Dense(16, relu)
- Dropout(0.2)
- Dense(1, sigmoid)

## Môi trường và phụ thuộc
Notebook đã được điều chỉnh để chạy trong môi trường hiện tại với Keras backend Torch (không dùng TensorFlow trên Python 3.13):
- `keras`
- `torch`
- `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

Cell cài đặt trong notebook:
- Cell 3: `%pip install keras`

## Cách chạy
1. Mở notebook `Chronic_Kidney_Disease_RNN.ipynb`.
2. Chạy lần lượt từ trên xuống dưới (khuyến nghị `Run All`).
3. Sau khi cài package, kernel có thể restart; khi đó chạy lại từ đầu.

## Kết quả gần đây
- Test split cho kết quả rất cao (gần/được 1.0 tùy lần chạy).
- 5-fold CV (Stratified) đã ghi nhận trung bình xấp xỉ:
  - Mean CV Accuracy ~ 0.9975 (+/- 0.0050)

## Lưu ý quan trọng
- Kết quả quá cao cần được diễn giải thận trọng.
- Đã bổ sung đánh giá cross-validation và tránh leakage trong CV bằng cách fit scaler trên train fold, transform val fold.
- Nếu muốn báo cáo nghiêm ngặt hơn, nên:
  - Thêm baseline (Logistic Regression, Random Forest, SVM)
  - Kiểm tra feature importance hoặc permutation importance
  - Thử external validation (nếu có tập độc lập)

## Cấu trúc thư mục
- `Chronic_Kidney_Disease_RNN.ipynb`: notebook phân tích chính
- `Chronic_Kidney_Disease/`: dữ liệu ARFF + file thông tin

## Tác giả
Khang Nguyen

📧 Email: khangnguyen2x0@gmail.com



# Dự đoán kết quả học tập từ hồ sơ nhập học

Ứng dụng Streamlit minh họa dự đoán ba trạng thái vào cuối thời lượng chuẩn của chương trình học. Chọn hồ sơ UCI trong tập kiểm tra hoặc nhập 17 biến. App dùng mô hình Random Forest đã huấn luyện để trả nhãn và xác suất ước lượng theo lớp.

## Chạy trên máy

Tại thư mục chứa `streamlit_app.py`, dùng Python 3.13.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Với hồ sơ test số 001, mô hình dự đoán **Bỏ học** với xác suất ước lượng **76,2%**. Nhãn thật của hồ sơ này là **Bỏ học**.

## Triển khai trên Streamlit Community Cloud

Chọn nhánh `main`, tệp chạy `streamlit_app.py` và Python 3.13. App đọc CSV và mô hình từ cùng thư mục.

## Tái lập

Notebook `Du_doan_ket_qua_hoc_tap.ipynb` chứa các bước chia tập, huấn luyện, kiểm tra và xuất lại `Mo_hinh.joblib`. Các biến và mã danh mục dùng trong app lấy từ bộ CSV gốc.

**Dữ liệu** Realinho và cộng sự (2021), [Predict Students’ Dropout and Academic Success](https://doi.org/10.24432/C5MC89), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

import pandas as pd
import streamlit as st


FIELD_LABELS = {
    "Age at enrollment": "Tuổi nhập học",
    "Admission grade": "Điểm tuyển sinh (0–200)",
    "Previous qualification (grade)": "Điểm văn bằng trước (0–200)",
    "Application order": "Thứ tự nguyện vọng",
    "Application mode": "Hình thức tuyển sinh",
    "Course": "Mã ngành",
    "Daytime/evening attendance": "Ca học",
    "Previous qualification": "Mã văn bằng trước",
    "Mother's qualification": "Trình độ của mẹ",
    "Father's qualification": "Trình độ của cha",
    "Mother's occupation": "Nghề nghiệp của mẹ",
    "Father's occupation": "Nghề nghiệp của cha",
    "Displaced": "Học xa nơi cư trú",
    "Debtor": "Có công nợ",
    "Tuition fees up to date": "Học phí đã cập nhật",
    "Scholarship holder": "Có học bổng",
    "International": "Sinh viên quốc tế",
}
NUMERIC_FIELDS = {
    "Age at enrollment": {"min_value": 1, "max_value": 120, "step": 1},
    "Admission grade": {"min_value": 0.0, "max_value": 200.0, "step": 0.1, "format": "%.2f"},
    "Previous qualification (grade)": {
        "min_value": 0.0, "max_value": 200.0, "step": 0.1, "format": "%.2f"
    },
    "Application order": {"min_value": 0, "max_value": 9, "step": 1},
}
BINARY_FIELDS = {
    "Displaced", "Debtor", "Tuition fees up to date", "Scholarship holder", "International"
}
SOURCE = "https://doi.org/10.24432/C5MC89"


@st.cache_resource
def load_study():
    # App và API dùng cùng pipeline và cùng phép kiểm tra đầu vào.
    from demo_api import bundle, examples, features, labels, predict, records

    choices = {
        field: sorted(set(records[field].dropna().astype(int)))
        for field in features
        if field not in NUMERIC_FIELDS
    }
    return bundle["name"], examples, features, labels, predict, choices


def format_category(field, value):
    if field == "Daytime/evening attendance":
        return "Ban ngày" if value else "Buổi tối"
    if field in BINARY_FIELDS:
        return "Có" if value else "Không"
    return str(value)


def display_value(value):
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:g}".replace(".", ",")


st.set_page_config(page_title="Dự đoán kết quả học tập", page_icon=":material/school:", layout="wide")
model_name, examples, features, labels, predict, choices = load_study()
st.title("Dự đoán kết quả học tập")
st.caption(f"{model_name} · 17 biến đầu vào từ hồ sơ nhập học")

mode = st.segmented_control(
    "Nguồn đầu vào", ["Hồ sơ mẫu UCI", "Nhập hồ sơ"], default="Hồ sơ mẫu UCI",
    selection_mode="single", required=True, key="mode",
)
inputs, result = st.columns([1.1, 1], gap="large")
profile_id = None
pending = None

with inputs:
    st.subheader("Hồ sơ đầu vào")
    if mode == "Hồ sơ mẫu UCI":
        profile_id = st.selectbox(
            "Chọn hồ sơ trong tập kiểm tra",
            options=range(len(examples)),
            format_func=lambda i: f"Hồ sơ {i + 1:03d}",
        )
        profile = examples.iloc[profile_id]
        main_fields = ["Age at enrollment", "Admission grade", "Course"]
        preview = pd.DataFrame(
            [(FIELD_LABELS[field], display_value(profile[field])) for field in main_fields],
            columns=["Thông tin", "Giá trị"],
        )
        st.dataframe(preview, hide_index=True, width="stretch", height="content")
        with st.expander("Xem đầy đủ 17 biến"):
            detail = pd.DataFrame(
                [(FIELD_LABELS[field], display_value(profile[field])) for field in features],
                columns=["Thông tin", "Giá trị"],
            )
            st.dataframe(detail, hide_index=True, width="stretch", height="content")
        if st.button("Dự đoán hồ sơ", type="primary", key="predict_sample"):
            pending = ({field: float(profile[field]) for field in features}, str(profile["Target"]))
    else:
        st.caption("Các trường dạng mã sử dụng bảng biến của UCI.")
        example = examples.iloc[0]
        with st.form("manual_profile"):
            form_left, form_right = st.columns(2)
            values = {}
            for index, field in enumerate(features):
                with (form_left if index < 9 else form_right):
                    if field in NUMERIC_FIELDS:
                        numeric_type = type(NUMERIC_FIELDS[field]["min_value"])
                        values[field] = st.number_input(
                            FIELD_LABELS[field], **NUMERIC_FIELDS[field],
                            value=numeric_type(example[field]), key=f"field_{index}",
                        )
                    else:
                        values[field] = st.selectbox(
                            FIELD_LABELS[field], choices[field],
                            index=choices[field].index(int(example[field])),
                            format_func=lambda value, name=field: format_category(name, value),
                            key=f"field_{index}",
                        )
            if st.form_submit_button("Dự đoán hồ sơ", type="primary"):
                pending = ({field: float(value) for field, value in values.items()}, None)

with result:
    st.subheader("Kết quả dự đoán")
    selection = (mode, profile_id)
    if pending is not None:
        values, actual = pending
        st.session_state.prediction = (selection, predict(values), actual)
    previous = st.session_state.get("prediction")
    if previous is None or previous[0] != selection:
        st.info("Chọn hồ sơ rồi bấm Dự đoán hồ sơ để xem kết quả.", icon=":material/info:")
    else:
        _, prediction, actual = previous
        st.metric("Nhãn dự đoán", prediction["label_vi"])
        if actual is not None:
            st.write(f"**Nhãn thật** {labels[actual]}")
        st.markdown("**Xác suất theo lớp**")
        for label, name in labels.items():
            probability = prediction["probabilities"][label]
            percent = f"{probability:.1%}".replace(".", ",")
            st.progress(float(probability), text=f"{name} · {percent}")
        st.caption("Xác suất ước lượng chưa được hiệu chỉnh.")

st.divider()
st.caption(f"Nguồn dữ liệu [UCI Machine Learning Repository]({SOURCE}) · CC BY 4.0")

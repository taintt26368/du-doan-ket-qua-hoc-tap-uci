import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from pydantic import FiniteFloat

BASE = Path(__file__).resolve().parent
bundle = joblib.load(BASE / "Mo_hinh.joblib")
features = bundle["feature_names"]
model = bundle["model"]

records = pd.read_csv(BASE / "data.csv", sep=";")
records.columns = records.columns.str.strip()
examples = records.iloc[bundle["test_indices"]]
labels = {"Dropout": "Bỏ học", "Enrolled": "Còn theo học", "Graduate": "Tốt nghiệp"}

app = FastAPI(
    title="Dự đoán kết quả học tập",
    description="Suy luận trên hồ sơ công khai của UCI. Xác suất ước lượng chưa được hiệu chỉnh.",
)


@app.get("/vi-du")
def sample():
    """Trả hồ sơ đầu tiên của tập test, kèm nhãn thật để đối chiếu."""
    row = examples.iloc[0]
    return {
        "input": json.loads(row[features].to_json(force_ascii=False)),
        "target": row["Target"],
    }


@app.post("/du-doan")
def predict(values: dict[str, FiniteFloat] = Body(openapi_examples={
    "uci": {"summary": "Hồ sơ UCI trong tập test", "value": sample()["input"]}
})):
    """Trả nhãn và xác suất ước lượng của ba trạng thái."""
    missing = sorted(set(features) - values.keys())
    extra = sorted(values.keys() - set(features))
    if missing or extra:
        raise HTTPException(422, detail={"cột_thiếu": missing, "cột_thừa": extra})
    for column in ["Admission grade", "Previous qualification (grade)"]:
        if not 0 <= values[column] <= 200:
            raise HTTPException(422, detail=f"{column} phải thuộc khoảng 0 đến 200.")
    if not 0 <= values["Application order"] <= 9 or values["Age at enrollment"] <= 0:
        raise HTTPException(422, detail="Tuổi nhập học hoặc thứ tự nguyện vọng nằm ngoài miền hợp lệ.")
    score_features = {"Admission grade", "Previous qualification (grade)"}
    if any(not values[c].is_integer() for c in features if c not in score_features):
        raise HTTPException(422, detail="Tuổi, thứ tự nguyện vọng và mã danh mục phải là số nguyên.")

    frame = pd.DataFrame([values], columns=features)
    if bundle["grade_gap"]:
        frame["Grade gap"] = frame["Admission grade"] - frame["Previous qualification (grade)"]
    probabilities = model.predict_proba(frame)[0]
    label = str(model.classes_[probabilities.argmax()])
    return {
        "model": bundle["name"],
        "label": label,
        "label_vi": labels[label],
        "probabilities": dict(zip(model.classes_.tolist(), probabilities.tolist(), strict=True)),
    }

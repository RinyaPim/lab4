import streamlit as st
import pandas as pd
import numpy as np

DATA_FILE = "data(2).csv"
TARGET = "species"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    # Min-Max scaling แบบเดียวกับใน notebook
    x_min = X.min()
    x_max = X.max()
    denominator = x_max - x_min
    denominator = denominator.replace(0, 1)

    X_scaled = (X - x_min) / denominator

    return df, X_scaled, y, x_min, x_max


def knn_predict(X_train, y_train, X_test, k=5):
    predictions = []

    for test_point in X_test:
        distances = []

        for i in range(len(X_train)):
            distance = 0.0

            for j in range(len(test_point)):
                distance += (test_point[j] - X_train[i][j]) ** 2

            distance = distance ** 0.5
            distances.append((distance, y_train[i]))

        distances.sort(key=lambda x: x[0])
        neighbors = distances[:k]

        votes = {}
        for distance, label in neighbors:
            votes[label] = votes.get(label, 0) + 1

        prediction = max(votes, key=votes.get)
        predictions.append(prediction)

    return predictions


st.set_page_config(
    page_title="KNN Plant Species Predictor",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 KNN Plant Species Predictor")
st.caption("Local Web App • K-Nearest Neighbors + Min-Max Scaling")

try:
    df, X_scaled, y, x_min, x_max = load_data()
except FileNotFoundError:
    st.error(f"ไม่พบไฟล์ {DATA_FILE} ในโฟลเดอร์เดียวกับ app.py")
    st.stop()

features = X_scaled.columns.tolist()

st.success(f"โหลดข้อมูลสำเร็จ: {len(df):,} samples • {len(features)} features")

with st.sidebar:
    st.header("KNN Settings")
    k = st.slider(
        "ค่า k",
        min_value=1,
        max_value=25,
        value=5,
        step=2,
        help="จำนวนเพื่อนบ้านที่ใช้โหวตผลลัพธ์"
    )

    st.divider()
    st.write(f"Training samples: **{len(df):,}**")
    st.write(f"Features: **{len(features)}**")
    st.write(f"Classes: **{y.nunique()}**")

st.subheader("กรอกข้อมูลสำหรับทำนาย")

input_data = {}

for feature in features:
    min_value = float(df[feature].min())
    max_value = float(df[feature].max())
    default = float(df[feature].median())

    input_data[feature] = st.number_input(
        feature,
        min_value=min_value,
        max_value=max_value,
        value=default,
        format="%.6f"
    )

if st.button("🔮 Predict", type="primary", use_container_width=True):
    X_test = pd.DataFrame([input_data], columns=features)

    # Min-Max scaling ด้วย min/max จาก training data เท่านั้น
    X_test_scaled = (X_test - x_min) / (x_max - x_min).replace(0, 1)

    with st.spinner("กำลังคำนวณ KNN..."):
        prediction = knn_predict(
            X_scaled.values,
            y.values,
            X_test_scaled.values,
            k=k
        )[0]

    st.subheader("ผลการทำนาย")
    st.success(f"🌿 **{prediction}**")

    with st.expander("ดูข้อมูลที่กรอกและข้อมูลหลัง Min-Max Scaling"):
        st.write("ข้อมูลที่กรอก")
        st.dataframe(X_test, use_container_width=True)

        st.write("ข้อมูลหลัง Scaling")
        st.dataframe(X_test_scaled, use_container_width=True)

st.divider()
st.caption("KNN implementation เขียนเอง ไม่ใช้ sklearn สำหรับการทำนาย")

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="centered")

FEATURES = [
    "Age", "Sex", "Education_level", "Marital_status", "Labor_status",
    "Smoking", "Alcohol_drinking", "Physical_inactivity",
    "High_salt_intake", "BMI", "Waist_circumference",
]

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "Diabetes_Logistic_Regression.pkl"
    return joblib.load(model_path)

st.title("🩺 Прогнозирование диабета")
st.caption("Учебная модель логистической регрессии, обученная на синтетических данных.")
st.warning("Не использовать для медицинской диагностики или принятия решений о лечении.")

try:
    model = load_model()
except Exception as exc:
    st.error("Не удалось загрузить модель. Проверьте версии библиотек и файл PKL.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

st.subheader("Введите показатели")
st.info("Значения категориальных полей — коды из исходного набора данных. Их смысл не установлен без словаря кодирования.")

with st.form("patient_form"):
    age = st.number_input("Возраст (Age)", min_value=1, max_value=120, value=40, step=1)
    bmi = st.number_input("BMI", min_value=1.0, max_value=100.0, value=25.0, step=0.1)
    waist = st.number_input("Окружность талии, см", min_value=20, max_value=250, value=80, step=1)
    sex = st.number_input("Sex (код)", min_value=0, max_value=100, value=0, step=1)
    education = st.number_input("Education_level (код)", min_value=0, max_value=100, value=4, step=1)
    marital = st.number_input("Marital_status (код)", min_value=0, max_value=100, value=1, step=1)
    labor = st.number_input("Labor_status (код)", min_value=0, max_value=100, value=1, step=1)
    smoking = st.selectbox("Smoking (код)", [0, 1])
    alcohol = st.selectbox("Alcohol_drinking (код)", [0, 1])
    inactivity = st.selectbox("Physical_inactivity (код)", [0, 1])
    salt = st.selectbox("High_salt_intake (код)", [0, 1])
    submitted = st.form_submit_button("Получить прогноз", use_container_width=True)

if submitted:
    data = pd.DataFrame([{
        "Age": age, "Sex": sex, "Education_level": education,
        "Marital_status": marital, "Labor_status": labor,
        "Smoking": smoking, "Alcohol_drinking": alcohol,
        "Physical_inactivity": inactivity, "High_salt_intake": salt,
        "BMI": bmi, "Waist_circumference": waist,
    }], columns=FEATURES)
    try:
        label = model.predict(data)[0]
        st.subheader("Результат")
        st.write(f"Предсказанный класс Diabetes: **{label}**")
        if hasattr(model, "predict_proba") and 1 in model.classes_:
            index = list(model.classes_).index(1)
            probability = float(model.predict_proba(data)[0][index])
            st.metric("Оценка вероятности класса 1", f"{probability:.1%}")
            st.progress(max(0.0, min(1.0, probability)))
        with st.expander("Входные данные"):
            st.dataframe(data, hide_index=True)
    except Exception as exc:
        st.error("Ошибка при прогнозировании.")
        st.code(f"{type(exc).__name__}: {exc}")

st.divider()
st.markdown(
    "<p style='text-align: center; color: gray; font-size: 14px;'>Created by Ayan</p>",
    unsafe_allow_html=True,
)


import streamlit as st
import pandas as pd
import joblib

# Настройка страницы
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

# Загрузка обученной модели
model = joblib.load("Diabetes_Logistic_Regression.pkl")

# Заголовок приложения
st.title("🩺 Прогнозирование риска сахарного диабета")

st.write(
    "Введите медико-биологические показатели "
    "для получения прогноза модели."
)

st.header("Данные пациента")

# Ввод количественных показателей
age = st.number_input(
    "Возраст", min_value=1, max_value=120, value=40
)

bmi = st.number_input(
    "Индекс массы тела (BMI)",
    min_value=1.0, value=25.0, step=0.1
)

waist = st.number_input(
    "Окружность талии (см)",
    min_value=1, value=80
)

# Ввод категориальных показателей
st.header("Социальные и поведенческие факторы")

sex = st.number_input(
    "Пол (код Sex)", step=1, value=0
)

education = st.number_input(
    "Уровень образования (код)", step=1, value=4
)

marital = st.number_input(
    "Семейное положение (код)", step=1, value=1
)

labor = st.number_input(
    "Трудовой статус (код)", step=1, value=1
)

smoking = st.selectbox("Курение (код)", [0, 1])

alcohol = st.selectbox(
    "Употребление алкоголя (код)", [0, 1]
)

inactivity = st.selectbox(
    "Физическая неактивность (код)", [0, 1]
)

salt = st.selectbox(
    "Высокое потребление соли (код)", [0, 1]
)

# Формирование входных данных
input_data = pd.DataFrame({
    'Age': [age],
    'Sex': [sex],
    'Education_level': [education],
    'Marital_status': [marital],
    'Labor_status': [labor],
    'Smoking': [smoking],
    'Alcohol_drinking': [alcohol],
    'Physical_inactivity': [inactivity],
    'High_salt_intake': [salt],
    'BMI': [bmi],
    'Waist_circumference': [waist]
})

# Получение прогноза
if st.button("Получить прогноз"):

    prediction = model.predict(input_data)[0]

    st.header("Результат прогнозирования")

    st.write("Предсказанный класс:", prediction)

    if 1 in model.classes_:
        class_index = list(model.classes_).index(1)

        probability = model.predict_proba(
            input_data
        )[0][class_index]

        st.metric(
            "Вероятность класса Diabetes = 1",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

    st.subheader("Введённые показатели")
    st.dataframe(input_data)

st.warning(
    "Модель обучена на синтетических данных. "
    "Приложение предназначено только для учебных целей "
    "и не является инструментом медицинской диагностики."
)

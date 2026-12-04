# Diabetes Risk Prediction

Учебное веб-приложение для классификации записей по признаку `Diabetes` с использованием логистической регрессии.

## Приложение
- Точка входа Streamlit: `app.py`
- Сохранённая обученная модель: `Diabetes_Logistic_Regression.pkl`
- Зависимости: `requirements.txt`
- Ноутбук с обучением и оценкой: `Diabetes_Risk_Analysis.ipynb`

## Входные признаки
`Age`, `Sex`, `Education_level`, `Marital_status`, `Labor_status`, `Smoking`, `Alcohol_drinking`, `Physical_inactivity`, `High_salt_intake`, `BMI`, `Waist_circumference`.

Целевая переменная: `Diabetes`.

Категориальные признаки в исходных данных представлены кодами; не следует приписывать им клинические значения без словаря кодировки.

## Запуск
```bash
pip install -r requirements.txt
streamlit run app.py
```

В Streamlit Community Cloud: repository `baksiykaan-svg/Diabetes-Risk-Predictions`, branch `main`, main file `app.py`, Python 3.12.

**Совместимость:** исходный PKL был создан в scikit-learn 1.6.1, поэтому в `requirements.txt` закреплена именно эта версия.

## Метрики из сохранённого Colab-ноутбука
- Accuracy: 0.8654
- Precision (класс 1): 0.6667
- Recall (класс 1): 0.25
- F1-score (класс 1): 0.3636
- ROC-AUC: 0.7869

## Ограничения
Набор данных синтетический. Приложение предназначено только для обучения и демонстрации машинного обучения, **не** для медицинской диагностики, оценки персонального медицинского риска или принятия лечебных решений.

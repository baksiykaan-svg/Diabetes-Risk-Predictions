from pathlib import Path
from io import BytesIO
from datetime import date
import math
import joblib
import pandas as pd
import streamlit as st
from matplotlib import get_data_path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

st.set_page_config(page_title="Diabetes AI | Ayan", page_icon="🩺", layout="wide")
LANG = {
"Русский": ["Прогнозирование диабета","Учебная модель логистической регрессии","Не для диагностики или лечения. Данные синтетические.","Введите показатели","Возраст","Рост, см","Вес, кг","Окружность талии, см","Пол","Образование","Семейное положение","Трудовой статус","Курение","Алкоголь","Физическая неактивность","Высокое потребление соли","Категории представлены кодами исходных данных; их расшифровка неизвестна.","Получить прогноз","Результат модели","Вероятность класса 1","Предсказанный класс","Скачать PDF-отчёт","Введённые показатели","Измените данные и повторите прогноз.","Ошибка загрузки модели","Ошибка прогнозирования","Отчёт модели","Код","Дата"],
"Қазақша": ["Диабетті болжау","Логистикалық регрессияның оқу моделі","Диагностикаға немесе емдеуге арналмаған. Деректер синтетикалық.","Көрсеткіштерді енгізіңіз","Жас","Бой, см","Салмақ, кг","Бел айналымы, см","Жыныс","Білім деңгейі","Отбасылық жағдай","Еңбек мәртебесі","Темекі шегу","Алкоголь","Дене белсенділігінің төмендігі","Тұзды көп тұтыну","Санаттар бастапқы деректер кодтарымен берілген; олардың мағынасы белгісіз.","Болжам алу","Модель нәтижесі","1-класс ықтималдығы","Болжанған класс","PDF есебін жүктеу","Енгізілген көрсеткіштер","Деректерді өзгертіп, қайта болжаңыз.","Модельді жүктеу қатесі","Болжау қатесі","Модель есебі","Код","Күні"],
"English": ["Diabetes prediction","Educational logistic regression model","Not for diagnosis or treatment. Synthetic data.","Enter measurements","Age","Height, cm","Weight, kg","Waist circumference, cm","Sex","Education","Marital status","Employment status","Smoking","Alcohol","Physical inactivity","High salt intake","Categories use dataset codes; their meanings are undocumented.","Get prediction","Model result","Class 1 probability","Predicted class","Download PDF report","Input measurements","Change inputs and run prediction again.","Model loading error","Prediction error","Model report","Code","Date"]
}
language = st.sidebar.selectbox("Language / Язык / Тіл", list(LANG), key="language")
t = LANG[language]
st.markdown("""<style>
.stApp {background: radial-gradient(ellipse at top right,#142e49,#0b1220 65%);}
[data-testid="stMetric"] {background:#14243a;border:1px solid #294764;border-radius:16px;padding:18px;}
[data-testid="stSidebar"] {background:#101b2d;}
.stButton button,.stDownloadButton button {border-radius:12px;}
</style>""", unsafe_allow_html=True)

FEATURES = ["Age","Sex","Education_level","Marital_status","Labor_status","Smoking","Alcohol_drinking","Physical_inactivity","High_salt_intake","BMI","Waist_circumference"]
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "Diabetes_Logistic_Regression.pkl")

def pdf_report(data, label, probability, height, weight, t):
    font = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    pdfmetrics.registerFont(TTFont("ReportFont", str(font)))
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=(595,842))
    c.setTitle("Diabetes AI - educational report")
    c.setFillColorRGB(.06,.13,.23)
    c.rect(0,735,595,107,fill=1,stroke=0)
    c.setFillColorRGB(1,1,1)
    c.setFont("ReportFont",22)
    c.drawString(40,785,t[26])
    c.setFont("ReportFont",11)
    c.drawString(40,760,f"{t[28]}: {date.today().isoformat()}  |  Created by Ayan")
    c.setFillColorRGB(.08,.15,.25)
    c.setFont("ReportFont",12)
    lines = [f"{t[19]}: {probability:.1%}",f"{t[20]}: {label}",f"{t[5]}: {height}",f"{t[6]}: {weight}"]
    labels = [t[4],t[8],t[9],t[10],t[11],t[12],t[13],t[14],t[15],"BMI",t[7]]
    lines += [f"{name}: {data[key]:.2f}" if key=="BMI" else f"{name}: {data[key]}" for key,name in zip(FEATURES,labels)]
    y=700
    for line in lines:
        c.drawString(40,y,line)
        y-=27
    c.setFont("ReportFont",10)
    for warning in (t[2],t[16]):
        line=""
        for word in warning.split():
            candidate=(line+" "+word).strip()
            if pdfmetrics.stringWidth(candidate,"ReportFont",10)>515:
                c.drawString(40,y,line); y-=15; line=word
            else:
                line=candidate
        c.drawString(40,y,line); y-=22
    c.save()
    return buffer.getvalue()

st.title("🩺 "+t[0])
st.caption(t[1])
st.warning(t[2])
try:
    model=load_model()
except Exception:
    st.error(t[24])
    st.stop()

st.subheader(t[3])
a,b,c=st.columns(3)
age=a.number_input(t[4],1,120,40,key="age")
height=b.number_input(t[5],50.0,250.0,170.0,step=1.0,key="height")
weight=c.number_input(t[6],10.0,350.0,70.0,step=0.5,key="weight")
bmi=weight/(height/100)**2
a.metric("BMI",f"{bmi:.2f}")
waist=b.number_input(t[7],20,250,80,key="waist")
st.info(t[16])
# Use only category values learned by the fitted encoder.
encoder=model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
cat_names=["Sex","Education_level","Marital_status","Labor_status","Smoking","Alcohol_drinking","Physical_inactivity","High_salt_intake"]
cols=st.columns(2)
values={}
for i,(name,choices) in enumerate(zip(cat_names,encoder.categories_)):
    values[name]=cols[i%2].selectbox(f"{t[8+i]} ({t[27]})",list(choices),key=name)
data={"Age":age,"BMI":bmi,"Waist_circumference":waist,**values}
signature=tuple(data[k] for k in FEATURES)+(height,weight)
if st.button(t[17],type="primary",use_container_width=True):
    try:
        frame=pd.DataFrame([data],columns=FEATURES)
        label=model.predict(frame)[0]
        probability=float(model.predict_proba(frame)[0][list(model.classes_).index(1)])
        st.session_state["result"]=(signature,int(label),probability)
    except Exception:
        st.session_state.pop("result",None)
        st.error(t[25])
result=st.session_state.get("result")
if result and result[0]==signature:
    _,label,p=result
    st.subheader(t[18])
    left,right=st.columns(2)
    with left:
        st.markdown(f"""<div role="img" aria-label="{p:.1%}" style="margin:12px auto;width:180px;height:180px;border-radius:50%;background:conic-gradient(#38bdf8 {p*360:.4f}deg,#24364d 0deg);display:grid;place-items:center"><div style="width:148px;height:148px;border-radius:50%;background:#101b2d;display:grid;place-items:center;color:white;font-size:32px;font-weight:700">{p:.1%}</div></div>""",unsafe_allow_html=True)
        st.caption(t[19])
    with right:
        st.metric(t[20],str(label))
        st.download_button(t[21],pdf_report(data,label,p,height,weight,t),file_name="Diabetes_AI_Report.pdf",mime="application/pdf")
    with st.expander(t[22]):
        st.dataframe(pd.DataFrame([data],columns=FEATURES),hide_index=True)
elif result:
    st.info(t[23])
st.divider()
st.markdown("<p style='text-align:center;color:#94a3b8'>Created by Ayan</p>",unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier

# 1. إعدادات الواجهة
st.set_page_config(page_title="نظام التنبؤ السلوكي - وزارة التربية", layout="wide")

# 2. محرك الذكاء الاصطناعي (تم تحديثه ليدخل "السلوك" كعامل مؤثر)
def train_model():
    # البيانات: [الحضور، المعدل، المسافة، المادة، السلوك(2:هادئ، 1:منطو، 0:مشاكس)]
    X = [
        [95, 90, 2, 1, 2], [40, 50, 15, 0, 0], [85, 80, 5, 1, 2],
        [30, 40, 20, 0, 1], [60, 55, 10, 0, 0], [98, 95, 1, 1, 2]
    ]
    y = [0, 1, 0, 1, 1, 0] # 0: مستقر، 1: خطر تسرب
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    return model

model = train_model()

# 3. واجهة المستخدم المتطورة
st.title("🛡️ المنصة الوطنية للتحليل السلوكي والتنبؤ التربوي")
st.markdown("---")

col_input, col_report = st.columns([1, 2])

with col_input:
    st.subheader("👤 ملف بيانات الطالب")
    name = st.text_input("اسم الطالب", "أحمد محمد")
    
    # محاور التقييم
    attendance = st.slider("نسبة الحضور (%)", 0, 100, 85)
    gpa = st.slider("المعدل الدراسي", 0, 100, 75)
    
    st.markdown("---")
    st.subheader("🧠 التقييم السلوكي")
    # استبدال ملاحظات المرشد بقائمة خيارات محددة
    behavior = st.selectbox(
        "وصف سلوك الطالب داخل الفصل:",
        options=[("هادئ ومتفاعل", 2), ("منطوٍ وغير مشارك", 1), ("مشاكس أو مثير للشغب", 0)]
    )
    
    dist = st.number_input("المسافة عن المدرسة (كم)", 0, 50, 5)
    fin = st.radio("الوضع المادي", ["مستقر", "يحتاج دعم"])
    fin_val = 1 if fin == "مستقر" else 0

    analyze_btn = st.button("تحليل الحالة السلوكية")

with col_report:
    if analyze_btn:
        # إجراء التنبؤ بناءً على السلوك والبيانات الأخرى
        prob = model.predict_proba([[attendance, gpa, dist, fin_val, behavior[1]]])[0][1] * 100
        
        st.subheader(f"📊 التقرير التحليلي للطالب: {name}")
        
        # عرض مستوى الخطورة بلون ديناميكي
        color = "red" if prob > 50 else "green"
        st.markdown(f"<h1 style='text-align: center; color: {color};'>{prob:.1f}%</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center;'>احتمالية التسرب بناءً على النمذجة السلوكية</p>", unsafe_allow_html=True)

        # تحليل التأثير السلوكي (مهم جداً للبحث)
        st.info(f"💡 ملاحظة تقنية: تم تصنيف السلوك ({behavior[0]}) كعامل مرجح في هذه النتيجة.")
        
        # رسم بياني يوضح أين يقع الطالب مقارنة بالحد الخطر
        fig = px.gauge = px.indicator = px.bar(x=["مستوى الطالب الحالي"], y=[prob], range_y=[0, 100],
                                             title="مقياس الخطورة التراكمي", labels={'y':'النسبة المئوية'})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("الرجاء إدخال البيانات للبدء.")

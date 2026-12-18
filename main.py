import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

st.set_page_config(page_title="알츠하이머병 예측 AI", layout="wide")
st.title("🧠 알츠하이머병 조기 선별 웹앱 (로지스틱 회귀)")

# 1. 데이터 로드, 전처리, 분할, 스케일링, 모델 학습 (화면에 안 뜨고 뒤에서만 실행)
@st.cache_resource
def load_and_train():
    df = pd.read_csv('alzheimers_disease_data.csv')
    df_clean = df.drop(columns=['PatientID', 'DoctorInCharge'])
    df_clean['PulsePressure'] = df_clean['SystolicBP'] - df_clean['DiastolicBP']

    X = df_clean.drop(columns=['Diagnosis'])
    y = df_clean['Diagnosis']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        'acc': accuracy_score(y_test, y_pred),
        'prec': precision_score(y_test, y_pred),
        'rec': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_prob),
        'cm': confusion_matrix(y_test, y_pred)
    }
    return X, scaler, model, metrics

X, scaler, model, metrics = load_and_train()

# ==========================================
# 탭 구성: [1] 위험도 예측 시뮬레이터 / [2] 모델 평가 결과
# ==========================================
tab1, tab2 = st.tabs(["🩺 알츠하이머병 위험도 예측", "📊 모델 성능 및 분석 결과"])

with tab1:
    st.subheader("주요 임상 지표를 입력해 위험도를 예측해 보세요")
    st.caption("※ 주요 6개 지표는 직접 조절하고, 나머지 항목은 데이터 평균값으로 자동 적용됩니다.")

    c1, c2 = st.columns(2)
    with c1:
        func_assess = st.slider("기능 평가 점수 (FunctionalAssessment, 0~10)", 0.0, 10.0, float(round(X['FunctionalAssessment'].mean(), 1)), 0.1)
        adl = st.slider("일상생활수행능력 (ADL, 0~10)", 0.0, 10.0, float(round(X['ADL'].mean(), 1)), 0.1)
        mmse = st.slider("간이정신상태검사 (MMSE, 0~30)", 0.0, 30.0, float(round(X['MMSE'].mean(), 1)), 0.5)
    with c2:
        mem_comp = st.selectbox("기억력 감퇴 호소 (MemoryComplaints)", [0, 1], format_func=lambda x: "없음 (0)" if x == 0 else "있음 (1)")
        behav_prob = st.selectbox("행동 문제 여부 (BehavioralProblems)", [0, 1], format_func=lambda x: "없음 (0)" if x == 0 else "있음 (1)")
        sys_bp = st.number_input("수축기 혈압 (SystolicBP)", 80, 200, int(round(X['SystolicBP'].mean())))
        dia_bp = st.number_input("이완기 혈압 (DiastolicBP)", 50, 130, int(round(X['DiastolicBP'].mean())))

    if st.button("예측하기", type="primary"):
        # 나머지 컬럼은 평균값으로 채우기
        input_data = X.mean().to_dict()
        input_data['FunctionalAssessment'] = func_assess
        input_data['ADL'] = adl
        input_data['MMSE'] = mmse
        input_data['MemoryComplaints'] = mem_comp
        input_data['BehavioralProblems'] = behav_prob
        input_data['SystolicBP'] = sys_bp
        input_data['DiastolicBP'] = dia_bp
        input_data['PulsePressure'] = sys_bp - dia_bp

        input_df = pd.DataFrame([input_data])[X.columns]
        input_scaled = scaler.transform(input_df)
        prob = model.predict_proba(input_scaled)[0][1]

        st.divider()
        if prob >= 0.5:
            st.error(f"### 예측 결과: 알츠하이머병 **고위험군** (발병 확률: **{prob*100:.1f}%**)")
        else:
            st.success(f"### 예측 결과: **정상군** (발병 확률: **{prob*100:.1f}%**)")
        st.caption("※ 본 결과는 학습용 데이터 기반 예측치이며, 의학적 진단을 대체하지 않습니다.")

with tab2:
    st.subheader("1️⃣ 로지스틱 회귀 평가 지표")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("정확도 (Accuracy)", f"{metrics['acc']:.4f}")
    m2.metric("정밀도 (Precision)", f"{metrics['prec']:.4f}")
    m3.metric("재현율 (Recall)", f"{metrics['rec']:.4f}")
    m4.metric("F1-Score", f"{metrics['f1']:.4f}")
    m5.metric("ROC-AUC", f"{metrics['auc']:.4f}")

    st.subheader("2️⃣ 혼동 행렬 (Confusion Matrix)")
    cm_df = pd.DataFrame(
        metrics['cm'],
        index=['실제 정상(0)', '실제 환자(1)'],
        columns=['예측 정상(0)', '예측 환자(1)']
    )
    st.dataframe(cm_df, use_container_width=True)

    st.subheader("3️⃣ 주요 변수 영향력 (회귀계수 Top 10)")
    coef_df = pd.DataFrame({'변수명': X.columns, '회귀계수': model.coef_[0]})
    coef_df['절댓값'] = coef_df['회귀계수'].abs()
    top10 = coef_df.sort_values(by='절댓값', ascending=False).head(10)
    st.bar_chart(top10.set_index('변수명')['회귀계수'])

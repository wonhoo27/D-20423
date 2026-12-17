import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. 데이터 불러오기 (CSV 파일이 main.py와 같은 폴더에 있어야 해!)
df = pd.read_csv('alzheimers_disease_data.csv')

# 2. 데이터 전처리 (df_clean 생성)
df_clean = df.drop(columns=['PatientID', 'DoctorInCharge'])
df_clean['PulsePressure'] = df_clean['SystolicBP'] - df_clean['DiastolicBP']

# 3. 독립변수(X)와 종속변수(y) 분리
X = df_clean.drop(columns=['Diagnosis'])
y = df_clean['Diagnosis']

# 4. 80:20 층화 분할 (Stratified Split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 5. 특성 스케일링 (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# (Streamlit 화면에서 잘 돌아갔는지 확인용)
import streamlit as st
st.write("✅ 전처리 및 분할 완료!")
st.write(f"학습 데이터: {X_train.shape[0]}명 / 평가 데이터: {X_test.shape[0]}명")

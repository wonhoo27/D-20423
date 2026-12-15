import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. 데이터 불러오기
df = pd.read_csv('alzheimers_disease_data.csv')
print(f"1) 원본 데이터 크기: {df.shape[0]}행 {df.shape[1]}열")

# 2. 결측치 및 중복 행 확인
missing_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()
print(f"2) 결측치 개수: {missing_count}건 / 중복 행 개수: {duplicate_count}건")

# 3. 불필요한 변수 제거 (PatientID: 단순 식별자, DoctorInCharge: 단일 상수값)
print(f"   - DoctorInCharge 고유값 확인: {df['DoctorInCharge'].unique()}")
df_clean = df.drop(columns=['PatientID', 'DoctorInCharge'])

# 4. 파생변수 생성: 맥압 (PulsePressure = 수축기 혈압 - 이완기 혈압)
df_clean['PulsePressure'] = df_clean['SystolicBP'] - df_clean['DiastolicBP']

print("\n3) 맥압(PulsePressure) 기초 통계량:")
print(df_clean[['SystolicBP', 'DiastolicBP', 'PulsePressure']].describe().round(2))
print(f"4) 전처리 후 데이터 크기: {df_clean.shape[0]}행 {df_clean.shape[1]}열")

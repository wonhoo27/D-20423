import pandas as pd

# 데이터 불러오기
df = pd.read_csv("데이터파일.csv")

# 데이터 기본 정보 확인
print(df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())

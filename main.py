from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 5. 독립변수(X)와 종속변수(y) 분리
X = df_clean.drop(columns=['Diagnosis'])
y = df_clean['Diagnosis']

# 6. 80:20 층화 분할 (Stratified Split)
# stratify=y 옵션으로 정상(0)과 환자(1) 비율을 원본과 동일하게 유지
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\n5) 데이터 분할 결과:")
print(f"   - 학습 데이터(X_train): {X_train.shape[0]}명 (80%)")
print(f"   - 평가 데이터(X_test) : {X_test.shape[0]}명 (20%)")
print(f"   - 학습셋 환자 비율: {y_train.mean()*100:.2f}% / 평가셋 환자 비율: {y_test.mean()*100:.2f}%")

# 7. 특성 스케일링 (StandardScaler) - 데이터 누수(Data Leakage) 차단
# 반드시 X_train 기준으로만 평균·표준편차를 학습(fit)하고, X_test는 변환(transform)만 수행
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"6) 스케일링 완료 -> X_train 평균: {X_train_scaled.mean():.4f}, 표준편차: {X_train_scaled.std():.4f}")

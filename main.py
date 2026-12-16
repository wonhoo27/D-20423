
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# 1. 데이터 불러오기
df = pd.read_csv("alzheimers_disease_data.csv")

# 2. 맥압 변수 생성
df["PulsePressure"] = df["SystolicBP"] - df["DiastolicBP"]

# 3. 불필요한 변수 제거
df = df.drop(columns=["PatientID", "DoctorInCharge"])

# 4. 입력 데이터와 예측 대상 분리
X = df.drop(columns=["Diagnosis"])
y = df["Diagnosis"]

# 5. 변수 유형별 분류
numeric_features = [
    "Age", "BMI", "AlcoholConsumption",
    "PhysicalActivity", "DietQuality", "SleepQuality",
    "SystolicBP", "DiastolicBP", "PulsePressure",
    "CholesterolTotal", "CholesterolLDL",
    "CholesterolHDL", "CholesterolTriglycerides",
    "MMSE", "FunctionalAssessment", "ADL"
]

categorical_features = [
    "Ethnicity", "EducationLevel"
]

# 이진형 변수는 0과 1을 그대로 유지
binary_features = [
    col for col in X.columns
    if col not in numeric_features + categorical_features
]

# 6. 전처리 도구 생성
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("binary", "passthrough", binary_features)
    ]
)

# 7. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. 분할 결과 확인
print("전체 데이터:", len(df))
print("학습 데이터:", len(X_train))
print("테스트 데이터:", len(X_test))

print("\n[학습 데이터 진단 분포]")
print(y_train.value_counts(normalize=True))

print("\n[테스트 데이터 진단 분포]")
print(y_test.value_counts(normalize=True))

print("\n데이터 분할 완료!")

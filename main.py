
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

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

# 7. 전처리 대상 확인
print("입력 변수 개수:", X.shape[1])
print("예측 대상 개수:", y.shape[0])
print("연속형 변수:", len(numeric_features))
print("범주형 변수:", len(categorical_features))
print("이진형 변수:", len(binary_features))

print("\n전처리 도구 생성 완료!")

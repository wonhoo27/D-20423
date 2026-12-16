
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# 1. 페이지 설정
st.set_page_config(
    page_title="알츠하이머 데이터 분석",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 알츠하이머병 데이터 분석 웹앱")
st.caption("데이터 탐색 · 전처리 · 모델 학습 및 평가")

st.info(
    "본 웹앱은 교육용 데이터 분석 프로젝트입니다. "
    "실제 의료 진단이나 개인의 발병 위험 판단에 사용할 수 없습니다."
)

# 2. 데이터 불러오기
@st.cache_data
def load_data():
    return pd.read_csv("alzheimers_disease_data.csv")

try:
    original_df = load_data()
except Exception as error:
    st.error(f"데이터 불러오기 오류: {error}")
    st.stop()

# 필수 열 확인
required_columns = [
    "Diagnosis", "SystolicBP", "DiastolicBP",
    "PatientID", "DoctorInCharge"
]

missing_columns = [
    col for col in required_columns
    if col not in original_df.columns
]

if missing_columns:
    st.error(f"필수 열이 없습니다: {missing_columns}")
    st.stop()

# 3. 데이터 전처리
df = original_df.copy()

# 맥압 변수 생성
df["PulsePressure"] = (
    df["SystolicBP"] - df["DiastolicBP"]
)

# 불필요한 변수 제거
df = df.drop(
    columns=["PatientID", "DoctorInCharge"]
)

# 입력 변수와 예측 대상 분리
X = df.drop(columns=["Diagnosis"])
y = df["Diagnosis"]

# 변수 유형별 분류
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

missing_features = [
    col for col in numeric_features + categorical_features
    if col not in X.columns
]

if missing_features:
    st.error(f"전처리 대상 열이 없습니다: {missing_features}")
    st.stop()

binary_features = [
    col for col in X.columns
    if col not in numeric_features + categorical_features
]

# 전처리 도구 생성
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        ("binary", "passthrough", binary_features)
    ]
)

# 4. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. 모델 생성 및 학습
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

try:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
except Exception as error:
    st.error(f"모델 학습 오류: {error}")
    st.stop()

# 6. 데이터 개요
st.header("1. 데이터 개요")

col1, col2, col3, col4 = st.columns(4)

col1.metric("전체 데이터", f"{len(original_df):,}개")
col2.metric("전체 변수", f"{original_df.shape[1]}개")
col3.metric("학습 데이터", f"{len(X_train):,}개")
col4.metric("테스트 데이터", f"{len(X_test):,}개")

with st.expander("원본 데이터 미리 보기"):
    st.dataframe(
        original_df.head(10),
        use_container_width=True
    )

st.subheader("진단 여부 분포")

diagnosis_counts = (
    original_df["Diagnosis"]
    .value_counts()
    .sort_index()
)

st.bar_chart(diagnosis_counts)

# 7. 전처리 정보
st.header("2. 데이터 전처리")

col1, col2, col3 = st.columns(3)

col1.metric("연속형 변수", len(numeric_features))
col2.metric("범주형 변수", len(categorical_features))
col3.metric("이진형 변수", len(binary_features))

st.markdown("""
- 연속형 변수: StandardScaler 표준화
- 범주형 변수: OneHotEncoder 원-핫 인코딩
- 이진형 변수: 기존 0과 1 유지
- 파생 변수: 맥압(PulsePressure) 생성
- 제외 변수: PatientID, DoctorInCharge
""")

# 8. 데이터 분할 결과
st.header("3. 데이터 분할")

col1, col2 = st.columns(2)

col1.metric("학습 데이터 비율", "80%")
col2.metric("테스트 데이터 비율", "20%")

split_df = pd.DataFrame({
    "학습 데이터": y_train.value_counts(normalize=True) * 100,
    "테스트 데이터": y_test.value_counts(normalize=True) * 100
}).fillna(0)

split_df.index.name = "Diagnosis"

st.write("진단 분포 비교 (%)")
st.dataframe(
    split_df.round(2),
    use_container_width=True
)

st.caption(
    "층화 추출을 적용하여 학습 데이터와 테스트 데이터의 "
    "진단 비율을 비슷하게 유지했습니다."
)

# 9. 모델 학습
st.header("4. 모델 학습")

st.success("로지스틱 회귀 모델 학습 완료!")

col1, col2 = st.columns(2)

col1.metric("알고리즘", "Logistic Regression")
col2.metric("최대 반복 횟수", "1,000")

st.write(
    "Pipeline을 이용해 전처리와 모델 학습을 연결했습니다. "
    "전처리 기준은 학습 데이터에만 적합하도록 설정했습니다."
)

# 10. 모델 평가
st.header("5. 모델 평가")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("정확도", f"{accuracy:.3f}")
col2.metric("정밀도", f"{precision:.3f}")
col3.metric("재현율", f"{recall:.3f}")
col4.metric("F1 점수", f"{f1:.3f}")

# 혼동 행렬
st.subheader("혼동 행렬")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

cm_df = pd.DataFrame(
    cm,
    index=["실제 0", "실제 1"],
    columns=["예측 0", "예측 1"]
)

st.dataframe(cm_df, use_container_width=True)

fig, ax = plt.subplots()

image = ax.imshow(cm)

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

fig.colorbar(image, ax=ax)

st.pyplot(fig)
plt.close(fig)

# 상세 평가 보고서
with st.expander("상세 평가 보고서"):
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
        output_dict=True
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True
    )

# 11. 변수 영향 분석
st.header("6. 변수 영향 분석")

try:
    fitted_preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    coefficients = classifier.coef_[0]

    coefficient_df = pd.DataFrame({
        "변수": feature_names,
        "회귀계수": coefficients,
        "절댓값": abs(coefficients)
    })

    coefficient_df = coefficient_df.sort_values(
        "절댓값",
        ascending=False
    )

    st.write("회귀계수 절댓값 상위 15개 변수")

    st.dataframe(
        coefficient_df.head(15)[
            ["변수", "회귀계수"]
        ],
        use_container_width=True
    )

    chart_df = (
        coefficient_df.head(15)
        .sort_values("회귀계수")
        .set_index("변수")[["회귀계수"]]
    )

    st.bar_chart(chart_df)

    st.caption(
        "회귀계수는 모델의 예측 방향과 관련된 값이며 "
        "인과관계를 증명하지 않습니다."
    )

except Exception as error:
    st.warning(f"변수 분석 오류: {error}")

# 12. 최종 요약
st.header("7. 분석 결과 요약")

st.write(
    f"전체 {len(original_df):,}개 데이터를 "
    f"학습용 {len(X_train):,}개와 "
    f"테스트용 {len(X_test):,}개로 분할했습니다."
)

st.write(
    f"테스트 데이터 정확도: {accuracy:.3f} / "
    f"정밀도: {precision:.3f} / "
    f"재현율: {recall:.3f} / "
    f"F1 점수: {f1:.3f}"
)

st.warning(
    "본 분석은 교육용 데이터에 대한 결과이며 "
    "실제 의료 진단에 사용할 수 없습니다."
)

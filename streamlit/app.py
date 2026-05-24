from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "iteration1" / "telco_churn_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "churn_model.joblib"
METRICS_PATH = PROJECT_DIR / "reports" / "model_metrics.json"
COMPARISON_PATH = PROJECT_DIR / "reports" / "model_comparison.csv"
IMPORTANCE_PATH = PROJECT_DIR / "reports" / "feature_importance.csv"
PREDICTIONS_PATH = PROJECT_DIR / "reports" / "test_predictions.csv"
SUMMARY_PATH = PROJECT_DIR / "PROJECT_COMPLETION_SUMMARY.txt"
REPORT_PATHS = [
    ("Предобработка данных", PROJECT_DIR / "reports" / "01_data_preprocessing_report.txt"),
    ("Подбор параметров модели", PROJECT_DIR / "reports" / "02_hyperparameter_tuning_report.txt"),
    ("Выбор моделей классификации", PROJECT_DIR / "reports" / "03_classification_models_report.txt"),
    ("Итоговое описание", SUMMARY_PATH),
]
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


st.set_page_config(
    page_title="Проект: отток абонентов",
    page_icon=":chart_with_downwards_trend:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_text(path: Path) -> str:
    if not path.exists():
        return "Файл не найден."
    return path.read_text(encoding="utf-8", errors="replace")


@st.cache_resource(show_spinner=False)
def load_model() -> Any | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def format_float(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "нет данных"


def artifact_status(path: Path) -> str:
    return "готово" if path.exists() else "нет файла"


def get_test_metrics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {}
    value = metrics.get("test_metrics", {})
    return value if isinstance(value, dict) else {}


def get_feature_names(model: Any, data: pd.DataFrame) -> list[str]:
    if model is not None and hasattr(model, "feature_names_in_"):
        return [str(col) for col in model.feature_names_in_]
    return [col for col in data.columns if col not in (TARGET_COLUMN, ID_COLUMN)]


def render_project_header(data: pd.DataFrame, metrics: dict[str, Any] | None) -> None:
    test_metrics = get_test_metrics(metrics)
    churn_rate = data[TARGET_COLUMN].eq("Yes").mean() if TARGET_COLUMN in data.columns else None

    st.title("Разработка модели оттока абонентов мобильной связи")
    st.caption("Учебный ML-проект: от анализа данных до сохраненной модели, отчетов и приложения для прогноза.")

    cols = st.columns(5)
    cols[0].metric("Клиенты", f"{len(data):,}")
    cols[1].metric("Признаки", f"{max(data.shape[1] - 2, 0)}")
    cols[2].metric("Доля оттока", f"{churn_rate:.1%}" if churn_rate is not None else "нет данных")
    cols[3].metric("Лучшая модель", str(metrics.get("best_model", "нет данных")) if metrics else "нет данных")
    cols[4].metric("ROC-AUC test", format_float(test_metrics.get("roc_auc")))


def render_meaning_tab() -> None:
    st.subheader("Описание")
    st.write(
        "Этот проект посвящен задаче прогнозирования оттока абонентов мобильной связи. "
        "Отток означает ситуацию, когда клиент прекращает пользоваться услугами компании. "
        "Для оператора связи это важная бизнес-проблема: привлечение нового клиента обычно "
        "дороже, чем удержание уже существующего, поэтому компании выгодно заранее понимать, "
        "какие абоненты находятся в зоне риска."
    )
    st.write(
        "В качестве исходных данных используется датасет Telco Customer Churn. В нем каждая "
        "строка описывает одного абонента: срок обслуживания, тип договора, способ оплаты, "
        "ежемесячные платежи, подключенные услуги и факт ухода клиента. Целевой признак "
        "Churn показывает, ушел клиент или остался. Модель учится находить связи между "
        "этими характеристиками и итоговым поведением абонента."
    )
    st.write(
        "Работа выполнена как полный цикл учебного ML-проекта. Сначала данные были изучены: "
        "проверены признаки, распределение целевого класса и качество исходной таблицы. "
        "После этого была выполнена предобработка: удален служебный идентификатор клиента, "
        "целевая переменная переведена в числовой формат, категориальные признаки "
        "закодированы, а числовые признаки подготовлены для обучения через pipeline."
    )
    st.write(
        "Дальше были обучены и сравнены несколько моделей классификации. Для каждой модели "
        "подбирались гиперпараметры через кросс-валидацию, чтобы сравнение было не случайным, "
        "а устойчивым. Основной метрикой выбран ROC-AUC, потому что в задаче оттока важно "
        "оценивать способность модели отделять клиентов с риском ухода от клиентов без риска, "
        "а классы в таких данных обычно распределены неравномерно."
    )
    st.write(
        "Итогом проекта стала сохраненная модель, набор метрик, сравнение алгоритмов, "
        "текстовые отчеты по трем задачам и Streamlit-приложение. В приложении можно посмотреть "
        "исходные данные, этапы предобработки, результаты подбора параметров, выбранную модель, "
        "важные признаки и выполнить прогноз для отдельного абонента."
    )


def render_data_tab(data: pd.DataFrame) -> None:
    st.subheader("Исходные данные")
    left, right = st.columns([1.2, 1])

    with left:
        st.write("Первые строки датасета")
        st.dataframe(data.head(30), hide_index=True, width="stretch")

    with right:
        st.write("Распределение целевого признака")
        if TARGET_COLUMN in data.columns:
            counts = data[TARGET_COLUMN].value_counts().rename_axis("Churn").reset_index(name="count")
            st.bar_chart(counts, x="Churn", y="count", width="stretch")

        st.write("Типы и пропуски")
        profile = pd.DataFrame(
            {
                "признак": data.columns,
                "тип": [str(dtype) for dtype in data.dtypes],
                "пропуски": data.isna().sum().values,
                "уникальных": [data[col].nunique(dropna=True) for col in data.columns],
            }
        )
        st.dataframe(profile, hide_index=True, width="stretch")


def render_preprocessing_tab(data: pd.DataFrame) -> None:
    st.subheader("Предобработка данных")
    numeric_features = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [
        col for col in data.columns if col not in [*numeric_features, TARGET_COLUMN, ID_COLUMN]
    ]

    cols = st.columns(4)
    cols[0].metric("Удалено ID", ID_COLUMN)
    cols[1].metric("Числовые признаки", str(len(numeric_features)))
    cols[2].metric("Категориальные признаки", str(len(categorical_features)))
    cols[3].metric("После OHE", "28 признаков")

    steps = pd.DataFrame(
        [
            ("Удаление служебного поля", "customerID не участвует в обучении."),
            ("Целевая переменная", "Churn: No -> 0, Yes -> 1."),
            ("Числовые признаки", "StandardScaler внутри sklearn Pipeline."),
            ("Категориальные признаки", "OneHotEncoder(handle_unknown='ignore')."),
            ("Train/test split", "80/20, stratify=y, random_state=42."),
        ],
        columns=["шаг", "реализация"],
    )
    st.dataframe(steps, hide_index=True, width="stretch")

    st.write("Числовые признаки")
    st.dataframe(data[numeric_features].describe().T, width="stretch")

    with st.expander("Текстовый отчет по предобработке"):
        st.text(load_text(REPORT_PATHS[0][1]))


def render_tuning_tab(metrics: dict[str, Any] | None, comparison: pd.DataFrame | None) -> None:
    st.subheader("Подбор параметров")
    st.write(
        "Для моделей использован GridSearchCV с 5-fold кросс-валидацией. Основная "
        "метрика сравнения - ROC-AUC, потому что в данных меньше клиентов с оттоком, "
        "чем клиентов без оттока."
    )

    if comparison is not None:
        view = comparison.copy()
        if "best_cv_roc_auc" in view.columns:
            view["best_cv_roc_auc"] = view["best_cv_roc_auc"].map(lambda x: f"{x:.4f}")
        st.dataframe(view, hide_index=True, width="stretch")

    if metrics:
        st.metric("Лучшая модель по CV", str(metrics.get("best_model", "нет данных")))
        st.json(metrics.get("best_params", {}))

    with st.expander("Текстовый отчет по подбору параметров"):
        st.text(load_text(REPORT_PATHS[1][1]))


def render_model_choice_tab(
    metrics: dict[str, Any] | None,
    comparison: pd.DataFrame | None,
    importance: pd.DataFrame | None,
) -> None:
    st.subheader("Выбор модели классификации")
    test_metrics = get_test_metrics(metrics)

    metric_cols = st.columns(5)
    metric_cols[0].metric("Accuracy", format_float(test_metrics.get("accuracy")))
    metric_cols[1].metric("Precision", format_float(test_metrics.get("precision")))
    metric_cols[2].metric("Recall", format_float(test_metrics.get("recall")))
    metric_cols[3].metric("F1", format_float(test_metrics.get("f1")))
    metric_cols[4].metric("ROC-AUC", format_float(test_metrics.get("roc_auc")))

    left, right = st.columns([1, 1])
    with left:
        st.write("Сравнение моделей")
        if comparison is not None:
            chart_data = comparison[["model", "best_cv_roc_auc"]].set_index("model")
            st.bar_chart(chart_data, width="stretch")
        else:
            st.info("Файл сравнения моделей не найден.")

    with right:
        st.write("Матрица ошибок")
        matrix = test_metrics.get("confusion_matrix")
        if matrix:
            confusion = pd.DataFrame(
                matrix,
                index=["Факт: нет оттока", "Факт: отток"],
                columns=["Прогноз: нет оттока", "Прогноз: отток"],
            )
            st.dataframe(confusion, width="stretch")
        else:
            st.info("Матрица ошибок не найдена.")

    st.write("Самые важные признаки")
    if importance is not None:
        top = importance.head(15).copy()
        st.bar_chart(top.set_index("feature")["importance"], width="stretch")
        st.dataframe(top, hide_index=True, width="stretch")
    else:
        st.info("Файл feature_importance.csv не найден.")

    with st.expander("Текстовый отчет по выбору моделей"):
        st.text(load_text(REPORT_PATHS[2][1]))


def default_value(data: pd.DataFrame, column: str) -> Any:
    if column not in data.columns or data[column].dropna().empty:
        return ""
    if pd.api.types.is_numeric_dtype(data[column]):
        return float(data[column].median())
    return str(data[column].mode(dropna=True).iloc[0])


def render_field_widget(data: pd.DataFrame, column: str, key_prefix: str) -> Any:
    value = default_value(data, column)
    series = data[column] if column in data.columns else pd.Series(dtype="object")

    if pd.api.types.is_numeric_dtype(series):
        min_value = float(series.min()) if not series.dropna().empty else 0.0
        max_value = float(series.max()) if not series.dropna().empty else 100.0
        step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.01
        return st.number_input(
            column,
            min_value=min_value,
            max_value=max_value,
            value=float(value),
            step=step,
            key=f"{key_prefix}_{column}",
        )

    choices = sorted(str(item) for item in series.dropna().unique())
    if choices:
        selected_index = choices.index(str(value)) if str(value) in choices else 0
        return st.selectbox(column, choices, index=selected_index, key=f"{key_prefix}_{column}")
    return st.text_input(column, value=str(value), key=f"{key_prefix}_{column}")


def prepare_prediction_frame(model: Any, data: pd.DataFrame, submitted: dict[str, Any]) -> pd.DataFrame:
    input_frame = pd.DataFrame([submitted])
    feature_names = get_feature_names(model, data)

    if all(feature in input_frame.columns for feature in feature_names):
        return input_frame[feature_names]

    fallback_columns = [col for col in data.columns if col != TARGET_COLUMN]
    if ID_COLUMN not in feature_names and ID_COLUMN in fallback_columns:
        fallback_columns.remove(ID_COLUMN)
    return input_frame[[col for col in fallback_columns if col in input_frame.columns]]


def yes_probability(model: Any, prediction_frame: pd.DataFrame) -> float | None:
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(prediction_frame)
    classes = [str(item).lower() for item in getattr(model, "classes_", [])]
    if "yes" in classes:
        return float(probabilities[0][classes.index("yes")])
    if len(probabilities[0]) == 2:
        return float(probabilities[0][1])
    return None


def render_prediction_tab(model: Any | None, data: pd.DataFrame) -> None:
    st.subheader("Проверка модели на отдельном абоненте")
    st.write("Форма использует сохраненный pipeline из models/churn_model.joblib.")

    if model is None:
        st.warning("Прогноз недоступен, потому что файл модели не найден.")
        return

    input_columns = [col for col in data.columns if col != TARGET_COLUMN]
    submitted: dict[str, Any] = {}

    with st.form("prediction_form"):
        grid = st.columns(3)
        for index, column in enumerate(input_columns):
            with grid[index % len(grid)]:
                if column == ID_COLUMN:
                    submitted[column] = st.text_input(column, value="abonent-vvod", key=f"predict_{column}")
                else:
                    submitted[column] = render_field_widget(data, column, "predict")

        predict_clicked = st.form_submit_button("Рассчитать риск оттока", width="stretch")

    if predict_clicked:
        try:
            prediction_frame = prepare_prediction_frame(model, data, submitted)
            prediction = model.predict(prediction_frame)[0]
            probability = yes_probability(model, prediction_frame)

            result_cols = st.columns(2)
            prediction_text = "Отток" if int(prediction) == 1 else "Нет оттока"
            result_cols[0].metric("Прогноз", prediction_text)
            result_cols[1].metric("Вероятность оттока", f"{probability:.1%}" if probability is not None else "нет данных")

            with st.expander("Данные, переданные в модель"):
                st.dataframe(prediction_frame, hide_index=True, width="stretch")
        except Exception as exc:
            st.error("Не удалось выполнить прогноз для загруженной модели.")
            st.exception(exc)


def render_reports_tab() -> None:
    st.subheader("Отчеты и итоговые файлы")
    rows = []
    for title, path in REPORT_PATHS:
        rows.append(
            {
                "документ": title,
                "путь": str(path.relative_to(PROJECT_DIR)),
                "статус": artifact_status(path),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    selected_title = st.selectbox("Открыть отчет", [title for title, _ in REPORT_PATHS])
    selected_path = dict(REPORT_PATHS)[selected_title]
    st.text_area(selected_title, load_text(selected_path), height=520)


def main() -> None:
    data = load_dataset()
    model = load_model()
    metrics = load_metrics()
    comparison = load_csv(COMPARISON_PATH)
    importance = load_csv(IMPORTANCE_PATH)

    if data is None:
        st.error(f"Набор данных не найден по пути {DATA_PATH}.")
        st.stop()

    render_project_header(data, metrics)

    tabs = st.tabs(
        [
            "Описание",
            "Данные",
            "Предобработка",
            "Подбор параметров",
            "Выбор модели",
            "Прогноз",
        ]
    )

    with tabs[0]:
        render_meaning_tab()
    with tabs[1]:
        render_data_tab(data)
    with tabs[2]:
        render_preprocessing_tab(data)
    with tabs[3]:
        render_tuning_tab(metrics, comparison)
    with tabs[4]:
        render_model_choice_tab(metrics, comparison, importance)
    with tabs[5]:
        render_prediction_tab(model, data)


if __name__ == "__main__":
    main()

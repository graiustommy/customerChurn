from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "iteration1" / "telco_churn_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
TARGET = "Churn"
DROP_COLUMNS = ["customerID"]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def make_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    if hasattr(value, "__class__") and value.__class__.__module__.startswith("sklearn"):
        return value.__class__.__name__
    return value


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET, *DROP_COLUMNS])
    y = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_features = [col for col in X.columns if col not in NUMERIC_FEATURES]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", make_encoder(), categorical_features),
        ]
    )


def build_searches(preprocessor: ColumnTransformer) -> dict[str, GridSearchCV]:
    base_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    candidates = {
        "Логистическая регрессия": {
            "estimator": base_pipeline,
            "params": {
                "model": [
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    )
                ],
                "model__C": [0.1, 1.0, 3.0],
                "model__solver": ["lbfgs"],
            },
        },
        "Случайный лес": {
            "estimator": base_pipeline,
            "params": {
                "model": [
                    RandomForestClassifier(
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                        n_jobs=-1,
                    )
                ],
                "model__n_estimators": [200, 400],
                "model__max_depth": [5, 8, None],
                "model__min_samples_leaf": [1, 5],
            },
        },
        "Градиентный бустинг": {
            "estimator": base_pipeline,
            "params": {
                "model": [GradientBoostingClassifier(random_state=RANDOM_STATE)],
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        },
    }
    return {
        name: GridSearchCV(
            spec["estimator"],
            spec["params"],
            scoring="roc_auc",
            cv=5,
            n_jobs=1,
            refit=True,
        )
        for name, spec in candidates.items()
    }


def get_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        values = np.zeros(len(feature_names))

    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_proba)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Нет оттока", "Отток"],
        output_dict=True,
    )
    report["доля правильных ответов"] = report.pop("accuracy")
    report["среднее по классам"] = report.pop("macro avg")
    report["взвешенное среднее"] = report.pop("weighted avg")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": report,
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
        "precision_recall_curve": {
            "precision": precision_curve.tolist(),
            "recall": recall_curve.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    searches = build_searches(build_preprocessor(X_train))
    summary_rows = []
    fitted_searches = {}

    for model_name, search in searches.items():
        search.fit(X_train, y_train)
        fitted_searches[model_name] = search
        summary_rows.append(
            {
                "model": model_name,
                "best_cv_roc_auc": search.best_score_,
                "best_params": search.best_params_,
            }
        )

    best_name, best_search = max(
        fitted_searches.items(),
        key=lambda item: item[1].best_score_,
    )
    best_model = best_search.best_estimator_
    test_metrics = evaluate(best_model, X_test, y_test)
    feature_importance = get_feature_importance(best_model)

    y_proba = best_model.predict_proba(X_test)[:, 1]
    predictions = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": best_model.predict(X_test),
            "churn_probability": y_proba,
        }
    )

    model_path = MODELS_DIR / "churn_model.joblib"
    joblib.dump(best_model, model_path)
    feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    predictions.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    metrics = {
        "project": "Разработка модели оттока абонентов мобильной связи",
        "dataset": {
            "path": str(DATA_PATH.relative_to(ROOT)),
            "rows": int(len(X)),
            "features": int(X.shape[1]),
            "target_positive_rate": float(y.mean()),
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "best_model": best_name,
        "best_cv_roc_auc": float(best_search.best_score_),
        "best_params": json_ready(best_search.best_params_),
        "test_metrics": json_ready(test_metrics),
        "model_comparison": json_ready(summary_rows),
        "top_features": json_ready(feature_importance.head(15).to_dict(orient="records")),
    }
    (REPORTS_DIR / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Лучшая модель: {best_name}")
    print(f"ROC-AUC на кросс-валидации: {best_search.best_score_:.4f}")
    print(f"ROC-AUC на тестовой выборке: {test_metrics['roc_auc']:.4f}")
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()

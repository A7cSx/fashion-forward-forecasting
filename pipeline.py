"""
Fashion Forward Forecasting — StyleSense
=========================================
Main ML pipeline: preprocessing, training, evaluation, and inference.

Usage:
    python pipeline.py
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import spacy
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    accuracy_score,
)

from transformer import SpacyTextPreprocessor

warnings.filterwarnings("ignore")

# ─── Constants ────────────────────────────────────────────────────────────────

DATA_PATH          = "reviews.csv"
MODEL_OUTPUT_PATH  = "stylesense_pipeline.pkl"

NUMERICAL_FEATURES   = ["Age", "Positive Feedback Count"]
CATEGORICAL_FEATURES = ["Division Name", "Department Name", "Class Name"]
TEXT_FEATURES        = ["Title", "Review Text"]
TARGET               = "Recommended IND"


# ─── Load Data ────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Load the reviews CSV and print a quick summary."""
    df = pd.read_csv(path)
    print(f"[Data] Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"[Data] Missing values:\n{df.isnull().sum()}\n")
    return df


# ─── Build Pipeline ───────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """
    Construct the full sklearn Pipeline:
        ColumnTransformer (numerical + categorical + text)
        → LogisticRegression
    """
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    text_pipeline = Pipeline([
        ("lemmatizer", SpacyTextPreprocessor()),
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=3,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("numerical",   numerical_pipeline,   NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ("text",        text_pipeline,        TEXT_FEATURES),
    ], remainder="drop")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])

    return pipeline


# ─── Hyperparameter Tuning ────────────────────────────────────────────────────

def tune_pipeline(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Run GridSearchCV and return the fitted search object."""
    param_grid = {
        "preprocessor__text__tfidf__max_features": [3000, 5000],
        "preprocessor__text__tfidf__ngram_range":  [(1, 1), (1, 2)],
        "classifier__C":                           [0.1, 1.0, 10.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    print("[Tuning] Starting GridSearchCV...")
    grid_search.fit(X_train, y_train)
    print(f"[Tuning] Best params : {grid_search.best_params_}")
    print(f"[Tuning] Best CV F1  : {grid_search.best_score_:.4f}\n")

    return grid_search


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Print classification metrics and plot confusion matrix."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=" * 50)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 50)
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["Not Recommended", "Recommended"]))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Not Recommended", "Recommended"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Confusion Matrix — Test Set", fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("[Eval] Confusion matrix saved → confusion_matrix.png")


# ─── Inference ────────────────────────────────────────────────────────────────

def predict_recommendation(model, age, title, review_text,
                           positive_feedback, division, department, product_class):
    """
    Predict whether a customer would recommend a product.

    Returns:
        dict with 'prediction' (0/1), 'probability', and 'label'.
    """
    new_review = pd.DataFrame([{
        "Clothing ID":             0,
        "Age":                     age,
        "Title":                   title,
        "Review Text":             review_text,
        "Positive Feedback Count": positive_feedback,
        "Division Name":           division,
        "Department Name":         department,
        "Class Name":              product_class,
    }])

    prediction  = model.predict(new_review)[0]
    probability = model.predict_proba(new_review)[0][1]

    return {
        "prediction":  int(prediction),
        "probability": round(float(probability), 3),
        "label":       "✅ Would Recommend" if prediction == 1 else "❌ Would NOT Recommend",
    }


# ─── Save / Load ──────────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Save] Pipeline saved → {path}")


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Split
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Split] Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    # 3. Build & tune
    pipeline    = build_pipeline()
    grid_search = tune_pipeline(pipeline, X_train, y_train)
    best_model  = grid_search.best_estimator_

    # 4. Evaluate
    evaluate_model(best_model, X_test, y_test)

    # 5. Save
    save_model(best_model, MODEL_OUTPUT_PATH)

    # 6. Quick inference demo
    demo = predict_recommendation(
        best_model,
        age=35, title="Absolutely love this!",
        review_text="This dress fits perfectly. I get so many compliments!",
        positive_feedback=10, division="General",
        department="Dresses", product_class="Dresses",
    )
    print(f"\n[Demo] Inference result: {demo}")


if __name__ == "__main__":
    main()

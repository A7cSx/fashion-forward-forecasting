# Fashion Forward Forecasting 🛍️
**StyleSense — Product Recommendation Predictor**

## Project Summary

StyleSense is a rapidly growing online women's clothing retailer facing a challenge: thousands of customer reviews are missing the "Recommended" label. This project builds a machine learning pipeline that predicts whether a customer would recommend a product based on their review text, age, product category, and feedback count.

The pipeline handles all three data types — numerical, categorical, and text — in a single unified `sklearn` Pipeline using `ColumnTransformer`. Text data is processed with **spaCy** (lemmatization, stopword removal) followed by **TF-IDF** vectorization. Hyperparameters are tuned via `GridSearchCV` with stratified cross-validation. The final model achieves **~88% accuracy** and **0.93 ROC-AUC** on the test set.

---

## Repository Files

| File | Description |
|---|---|
| `pipeline.py` | Main script: loads data, builds the ML pipeline, runs GridSearchCV, evaluates the model, saves the trained pipeline, and runs an inference demo |
| `transformer.py` | Custom sklearn transformer (`SpacyTextPreprocessor`) that combines `Title` + `Review Text` and applies spaCy lemmatization |
| `notebook.ipynb` | Jupyter Notebook with full walkthrough: EDA, pipeline construction, tuning, evaluation, feature importance visualizations, and inference |
| `reviews.csv` | Dataset: 18,442 women's clothing reviews with rating, age, category, and recommendation label |
| `requirements.txt` | Python dependencies |
| `confusion_matrix.png` | Confusion matrix plot generated after model evaluation (auto-created on run) |
| `stylesense_pipeline.pkl` | Saved trained pipeline (auto-created on run) |

---

## Dataset Features

| Column | Type | Description |
|---|---|---|
| `Age` | Numerical | Customer age |
| `Positive Feedback Count` | Numerical | Upvotes from other customers |
| `Division Name` | Categorical | Top-level product division |
| `Department Name` | Categorical | Product department |
| `Class Name` | Categorical | Product class |
| `Title` | Text | Short review title |
| `Review Text` | Text | Full review body |
| `Recommended IND` | **Target** | 1 = recommends, 0 = does not recommend |

---

## Pipeline Architecture

```
Raw DataFrame
      │
      ▼
ColumnTransformer
  ├── Numerical  → SimpleImputer(median)   → StandardScaler
  ├── Categorical→ SimpleImputer(frequent) → OneHotEncoder
  └── Text       → SpacyTextPreprocessor   → TfidfVectorizer
      │
      ▼
LogisticRegression(class_weight='balanced')
      │
      ▼
GridSearchCV (5-fold StratifiedKFold, scoring=F1)
```

---

## Setup & Installation

```bash
# 1. Clone or download the project
# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy English model
python -m spacy download en_core_web_sm

# 4. Place reviews.csv in the project folder
```

---

## Usage

**Run the full pipeline (train + evaluate + save):**
```bash
python pipeline.py
```

**Run the Jupyter Notebook (interactive walkthrough):**
```bash
jupyter notebook notebook.ipynb
```

---

## Model Results

| Metric | Score |
|---|---|
| Accuracy | 0.8756 |
| ROC-AUC | 0.9311 |
| F1 (Recommended) | 0.92 |
| F1 (Not Recommended) | 0.69 |

> Note: Class imbalance (82% recommend / 18% do not) is handled via `class_weight='balanced'` and evaluated using F1 score rather than accuracy alone.

---

## Dependencies

- `scikit-learn`
- `pandas`
- `numpy`
- `spacy`
- `matplotlib`
- `seaborn`

"""Churn model: data preparation, training, explanation and campaign value."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIC = ["tenure"]
CATEGORIES = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
              "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORIES
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                   "StreamingTV", "StreamingMovies"]


def prepare(df):
    """Clean a raw Telco table. Raises ValueError if columns are missing."""
    missing = [c for c in FEATURES + ["MonthlyCharges"] if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    out = df.copy()
    out["SeniorCitizen"] = out["SeniorCitizen"].replace({0: "No", 1: "Yes", "0": "No", "1": "Yes"})
    for column in ["tenure", "MonthlyCharges"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["tenure", "MonthlyCharges"])
    if out.empty:
        raise ValueError("No rows with a numeric tenure and MonthlyCharges.")
    out[CATEGORIES] = out[CATEGORIES].fillna("Unknown").astype(str)
    return out


def load():
    return prepare(pd.read_csv(DATA))


def pipeline(estimator):
    columns = make_column_transformer((StandardScaler(), NUMERIC),
                                      (OneHotEncoder(handle_unknown="ignore"), CATEGORIES))
    return make_pipeline(columns, estimator)


def candidates():
    return {"Logistic Regression": LogisticRegression(max_iter=3000),
            "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
            "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.03, max_depth=3, max_iter=250,
                                                                random_state=42)}


def train(df):
    """Fit on 80% of the data. The threshold comes from cross-validation on that 80% only."""
    y = (df["Churn"] == "Yes").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(df[FEATURES], y, test_size=0.2, stratify=y,
                                                        random_state=42)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    model = pipeline(LogisticRegression(max_iter=3000))
    oof = cross_val_predict(model, x_train, y_train, cv=folds, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    threshold = float(thresholds[np.argmax(f1[:-1])])
    model.fit(x_train, y_train)
    # Scores for existing customers, each from a model that never saw that customer
    unseen = cross_val_predict(pipeline(LogisticRegression(max_iter=3000)), df[FEATURES], y, cv=folds,
                               method="predict_proba")[:, 1]
    return {"model": model, "threshold": threshold, "x_train": x_train, "x_test": x_test, "y_train": y_train,
            "y_test": y_test, "p_test": model.predict_proba(x_test)[:, 1], "unseen": unseen}


def compare(x_train, y_train):
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, estimator in candidates().items():
        scores = cross_val_score(pipeline(estimator), x_train, y_train, cv=folds, scoring="roc_auc")
        rows.append({"Model": name, "ROC-AUC (5-fold)": scores.mean(), "Std": scores.std()})
    return pd.DataFrame(rows)


def explain(model, x_train, row):
    """Effect of each field on the log-odds, compared with the average training customer."""
    columns, linear = model[0], model[-1]
    dense = lambda m: m.toarray() if hasattr(m, "toarray") else np.asarray(m)
    effect = (dense(columns.transform(row))[0] - dense(columns.transform(x_train)).mean(axis=0)) * linear.coef_[0]
    totals = {}
    for name, value in zip(columns.get_feature_names_out(), effect):
        field = name.split("__")[1].split("_")[0]
        totals[field] = totals.get(field, 0) + value
    return pd.Series(totals).sort_values(key=np.abs, ascending=False)


def what_if(model, row):
    """Change one thing at a time and report the new churn probability, biggest drop first."""
    current = model.predict_proba(row)[0, 1]
    record = row.iloc[0]
    options = []
    if record["Contract"] == "Month-to-month":
        options += [("Move to a one-year contract", {"Contract": "One year"}),
                    ("Move to a two-year contract", {"Contract": "Two year"})]
    if record["InternetService"] != "No":
        for column, label in [("TechSupport", "Add tech support"), ("OnlineSecurity", "Add online security")]:
            if record[column] == "No":
                options.append((label, {column: "Yes"}))
    if "automatic" not in record["PaymentMethod"]:
        options.append(("Switch to automatic payment", {"PaymentMethod": "Bank transfer (automatic)"}))
    rows = [{"Action": label, "New risk": model.predict_proba(row.assign(**change))[0, 1]}
            for label, change in options]
    out = pd.DataFrame(rows, columns=["Action", "New risk"])
    out["Change"] = out["New risk"] - current
    return out[out["Change"] < 0].sort_values("Change")


def campaign(probability, churned, monthly, cost, success, months):
    """Cumulative net value when contacting customers in order of expected value.

    `success` is the share of would-be churners an offer keeps. Both it and `cost` are assumptions.
    """
    probability, churned, monthly = (np.asarray(v, dtype=float) for v in (probability, churned, monthly))
    order = np.argsort(-(probability * success * monthly * months - cost))
    gain = churned[order] * success * monthly[order] * months - cost
    return order, np.concatenate([[0], np.cumsum(gain)])

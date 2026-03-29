import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import altair as alt
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
    import xgboost as xgb

    return (
        StandardScaler,
        accuracy_score,
        alt,
        confusion_matrix,
        mo,
        pl,
        roc_auc_score,
        roc_curve,
        train_test_split,
        xgb,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Pima Indians Diabetes — XGBoost Classifier

    Binary classification to predict diabetes onset from diagnostic measurements.
    The dataset contains **768 records** from female patients of Pima Indian heritage
    with 8 medical features and a binary target (`Outcome`: 1 = diabetic, 0 = non-diabetic).
    """)
    return


@app.cell
def _(pl):
    df_raw = pl.read_csv("data/pima-indians-diabetes.csv")
    df_raw
    return (df_raw,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Data Preprocessing

    Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`
    are physiologically impossible — they indicate missing measurements and are replaced
    with the column median before scaling.
    """)
    return


@app.cell
def _(df_raw, pl):
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    feature_cols = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]
    df_clean = df_raw.with_columns([
        pl.when(pl.col(c) == 0).then(None).otherwise(pl.col(c)).alias(c)
        for c in zero_cols
    ]).with_columns([
        pl.col(c).fill_null(pl.col(c).median())
        for c in zero_cols
    ])
    X = df_clean.select(feature_cols).to_numpy()
    y = df_clean["Outcome"].to_numpy()
    df_clean
    return X, feature_cols, y


@app.cell
def _(mo):
    mo.md(r"""
    ## Model Configuration
    """)
    return


@app.cell
def _(mo):
    n_estimators_slider = mo.ui.slider(50, 500, step=50, value=200, label="n_estimators")
    max_depth_slider = mo.ui.slider(2, 10, step=1, value=4, label="max_depth")
    learning_rate_slider = mo.ui.slider(0.01, 0.30, step=0.01, value=0.10, label="learning_rate")
    test_size_slider = mo.ui.slider(0.10, 0.40, step=0.05, value=0.20, label="test_size")
    mo.vstack([
        mo.md("**Hyperparameters**"),
        n_estimators_slider,
        max_depth_slider,
        learning_rate_slider,
        mo.md("**Train / test split**"),
        test_size_slider,
    ])
    return (
        learning_rate_slider,
        max_depth_slider,
        n_estimators_slider,
        test_size_slider,
    )


@app.cell
def _(
    StandardScaler,
    X,
    learning_rate_slider,
    max_depth_slider,
    n_estimators_slider,
    test_size_slider,
    train_test_split,
    xgb,
    y,
):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size_slider.value,
        random_state=42,
        stratify=y,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = xgb.XGBClassifier(
        n_estimators=n_estimators_slider.value,
        max_depth=max_depth_slider.value,
        learning_rate=learning_rate_slider.value,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    return model, y_pred, y_prob, y_test


@app.cell
def _(mo):
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _(accuracy_score, mo, roc_auc_score, y_pred, y_prob, y_test):
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    mo.md(f"""
    | Metric | Value |
    |--------|-------|
    | **Accuracy** | {acc:.1%} |
    | **ROC-AUC** | {auc:.3f} |
    | **Test samples** | {len(y_test)} |
    """)
    return


@app.cell
def _(alt, confusion_matrix, pl, y_pred, y_test):
    cm = confusion_matrix(y_test, y_pred)
    labels = ["Non-diabetic", "Diabetic"]
    cm_df = pl.DataFrame({
        "Actual": [labels[i] for i in range(2) for _ in range(2)],
        "Predicted": [labels[j] for _ in range(2) for j in range(2)],
        "Count": cm.flatten().tolist(),
    })
    base = alt.Chart(cm_df).encode(
        x=alt.X("Predicted:N", title="Predicted"),
        y=alt.Y("Actual:N", title="Actual"),
        tooltip=["Actual", "Predicted", "Count"],
    ).properties(title="Confusion Matrix", width=280, height=220)
    heatmap = base.mark_rect().encode(
        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
    )
    text = base.mark_text(fontSize=20, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(
            alt.datum.Count > int(cm.max() / 2),
            alt.value("white"),
            alt.value("black"),
        ),
    )
    heatmap + text
    return


@app.cell
def _(alt, feature_cols, model, pl):
    fi_df = pl.DataFrame({
        "Feature": feature_cols,
        "Importance": model.feature_importances_.tolist(),
    }).sort("Importance", descending=True)
    alt.Chart(fi_df).mark_bar().encode(
        x=alt.X("Importance:Q", title="Mean gain"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        color=alt.Color("Importance:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
    ).properties(title="Feature Importances", width=400, height=250)
    return


@app.cell
def _(alt, pl, roc_curve, y_prob, y_test):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_df = pl.DataFrame({"FPR": fpr.tolist(), "TPR": tpr.tolist()})
    diag_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    roc_line = (
        alt.Chart(roc_df)
        .mark_line(color="steelblue")
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate"),
            y=alt.Y("TPR:Q", title="True Positive Rate"),
            tooltip=[alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
        )
        .properties(title="ROC Curve", width=350, height=300)
    )
    diagonal = alt.Chart(diag_df).mark_line(strokeDash=[5, 5], color="gray").encode(
        x="x:Q",
        y="y:Q",
    )
    roc_line + diagonal
    return


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    from sklearn.linear_model import Lasso
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    from xgboost import XGBRegressor
    import altair as alt

    return (
        Lasso,
        XGBRegressor,
        alt,
        mean_squared_error,
        mo,
        np,
        pl,
        r2_score,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md("""
    # Ames Housing Dataset
    """)
    return


@app.cell
def _(pl):
    df = pl.read_csv("data/ames-housing.csv", null_values=["NA"])
    df
    return (df,)


@app.cell
def _(df, mo):
    mo.md(
        f"""
        ## Summary

        - **Rows**: {df.height:,}
        - **Columns**: {df.width}
        """
    )
    return


@app.cell
def _(df):
    df.describe()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Lasso Regression
    """)
    return


@app.cell
def _(df, pl):
    # Select numeric columns only and drop the target + identifiers
    numeric_df = df.select(pl.col(pl.NUMERIC_DTYPES)).drop("Order", "PID")
    # Drop rows with any nulls for a clean training set
    clean_df = numeric_df.drop_nulls()
    clean_df
    return (clean_df,)


@app.cell
def _(Lasso, clean_df, mean_squared_error, mo, np, r2_score, train_test_split):
    X = clean_df.drop("SalePrice").to_numpy()
    y = clean_df["SalePrice"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lasso = Lasso(alpha=1000, random_state=42)
    lasso.fit(X_train, y_train)

    y_pred = lasso.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    mo.md(
        f"""
        ### Results

        - **Alpha**: {lasso.alpha}
        - **RMSE**: {rmse:,.0f}
        - **R²**: {r2:.3f}
        - **Non-zero coefficients**: {(lasso.coef_ != 0).sum()} / {len(lasso.coef_)}
        """
    )
    return X_test, X_train, lasso, y_test, y_train


@app.cell
def _(clean_df, lasso, mo, pl):
    feature_names = clean_df.drop("SalePrice").columns
    coefs = pl.DataFrame({
        "Feature": feature_names,
        "Coefficient": lasso.coef_,
    }).filter(pl.col("Coefficient") != 0).sort(pl.col("Coefficient").abs(), descending=True)

    mo.md("### Non-zero Lasso Coefficients")
    return (coefs,)


@app.cell
def _(coefs):
    coefs
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## XGBoost Regression
    """)
    return


@app.cell
def _(
    XGBRegressor,
    X_test,
    X_train,
    mean_squared_error,
    mo,
    np,
    r2_score,
    y_test,
    y_train,
):
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
    xgb.fit(X_train, y_train)

    y_pred_xgb = xgb.predict(X_test)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    r2_xgb = r2_score(y_test, y_pred_xgb)

    mo.md(
        f"""
        ### Results

        - **n_estimators**: {xgb.n_estimators}
        - **RMSE**: {rmse_xgb:,.0f}
        - **R²**: {r2_xgb:.3f}
        """
    )
    return (xgb,)


@app.cell
def _(clean_df, mo, pl, xgb):
    xgb_importance = pl.DataFrame({
        "Feature": clean_df.drop("SalePrice").columns,
        "Importance": xgb.feature_importances_,
    }).sort("Importance", descending=True).head(20)

    mo.md("### Top 20 Feature Importances")
    return (xgb_importance,)


@app.cell
def _(alt, xgb_importance):
    chart = (
        alt.Chart(xgb_importance)
        .mark_bar()
        .encode(
            x=alt.X("Importance:Q", title="Feature Importance"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
        )
        .properties(
            title="XGBoost Top 20 Feature Importances",
            width=500,
            height=400,
        )
    )

    chart
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

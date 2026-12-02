from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import chi2_contingency, kruskal


st.set_page_config(page_title="Retail Sales Dashboard", layout="wide")

DATA_FILE = Path(__file__).resolve().parent / "retail_sales_dataset.csv"
AGE_LABELS = ["19 and under", "20-29", "30-39", "40-49", "50-59", "60+"]


@st.cache_data
def load_data(file_path):
    data = pd.read_csv(file_path)
    required_columns = {
        "Transaction ID",
        "Date",
        "Customer ID",
        "Gender",
        "Age",
        "Product Category",
        "Quantity",
        "Total Amount",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    age_bins = [0, 19, 29, 39, 49, 59, float("inf")]
    data["AgeGroup"] = pd.cut(
        data["Age"], bins=age_bins, labels=AGE_LABELS, include_lowest=True
    )

    season_map = {
        12: "Winter (Dec-Feb)",
        1: "Winter (Dec-Feb)",
        2: "Winter (Dec-Feb)",
        3: "Spring (Mar-May)",
        4: "Spring (Mar-May)",
        5: "Spring (Mar-May)",
        6: "Summer (Jun-Aug)",
        7: "Summer (Jun-Aug)",
        8: "Summer (Jun-Aug)",
        9: "Fall (Sep-Nov)",
        10: "Fall (Sep-Nov)",
        11: "Fall (Sep-Nov)",
    }
    data["Season"] = data["Date"].dt.month.map(season_map)
    return data


@st.cache_data
def evaluate_model(data):
    features = data[["Age", "Gender", "Season"]]
    target = data["Product Category"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["Gender", "Season"]),
            ("numeric", "passthrough", ["Age"]),
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    baseline = DummyClassifier(strategy="most_frequent")

    model.fit(x_train, y_train)
    baseline.fit(x_train, y_train)
    model_predictions = model.predict(x_test)
    baseline_predictions = baseline.predict(x_test)

    metrics = pd.DataFrame(
        [
            {
                "Model": "Random Forest",
                "Accuracy": accuracy_score(y_test, model_predictions),
                "Macro F1": f1_score(y_test, model_predictions, average="macro"),
            },
            {
                "Model": "Most Frequent Baseline",
                "Accuracy": accuracy_score(y_test, baseline_predictions),
                "Macro F1": f1_score(y_test, baseline_predictions, average="macro"),
            },
        ]
    )

    labels = model.named_steps["classifier"].classes_
    matrix = confusion_matrix(y_test, model_predictions, labels=labels)
    confusion = pd.DataFrame(matrix, index=labels, columns=labels)
    return metrics, confusion


@st.cache_data
def analyze_statistics(data):
    gender_table = pd.crosstab(data["Gender"], data["Product Category"])
    age_table = pd.crosstab(data["AgeGroup"], data["Product Category"])

    test_results = []
    expected_count_mins = []
    for group_name, table in [
        ("Gender vs Product Category", gender_table),
        ("Age Group vs Product Category", age_table),
    ]:
        chi2, p_value, dof, expected = chi2_contingency(table)
        n = table.to_numpy().sum()
        dimension = min(table.shape[0] - 1, table.shape[1] - 1)
        effect_size = (chi2 / (n * dimension)) ** 0.5
        expected_min = float(expected.min())
        expected_count_mins.append(expected_min)
        test_results.append(
            {
                "Analysis": group_name,
                "Test": "Chi-square",
                "Statistic": chi2,
                "DegreesOfFreedom": dof,
                "PValue": p_value,
                "EffectSize": effect_size,
                "EffectMeasure": "Cramer's V",
                "Conclusion": (
                    "Association detected"
                    if p_value < 0.05
                    else "No significant association detected"
                ),
                "MinExpectedCount": expected_min,
            }
        )

    transaction_amounts = (
        data.groupby(
            ["Transaction ID", "AgeGroup"],
            observed=True,
            as_index=False,
        )
        .agg(PurchaseAmount=("Total Amount", "sum"))
    )
    age_amount_groups = [
        group["PurchaseAmount"].to_numpy()
        for _, group in transaction_amounts.groupby("AgeGroup", observed=True)
    ]
    h_statistic, p_value = kruskal(*age_amount_groups)
    n = sum(len(group) for group in age_amount_groups)
    group_count = len(age_amount_groups)
    epsilon_squared = max(
        0.0,
        (h_statistic - group_count + 1) / (n - group_count),
    )
    test_results.append(
        {
            "Analysis": "Purchase Amount vs Age Group",
            "Test": "Kruskal-Wallis",
            "Statistic": h_statistic,
            "DegreesOfFreedom": group_count - 1,
            "PValue": p_value,
            "EffectSize": epsilon_squared,
            "EffectMeasure": "Epsilon-squared",
            "Conclusion": (
                "Age-group distributions differ"
                if p_value < 0.05
                else "No significant difference detected"
            ),
            "MinExpectedCount": float("nan"),
        }
    )

    amount_summary = (
        transaction_amounts.groupby("AgeGroup", observed=True)
        .agg(
            Transactions=("PurchaseAmount", "count"),
            Median=("PurchaseAmount", "median"),
            Q1=("PurchaseAmount", lambda values: values.quantile(0.25)),
            Q3=("PurchaseAmount", lambda values: values.quantile(0.75)),
        )
        .reset_index()
    )
    return (
        pd.DataFrame(test_results),
        gender_table,
        age_table,
        transaction_amounts,
        amount_summary,
        expected_count_mins,
    )


try:
    df = load_data(str(DATA_FILE))
except FileNotFoundError as error:
    st.error(f"Could not find the dataset: {DATA_FILE}")
    st.stop()

st.title("Retail Sales Dashboard")
st.caption("Explore sales trends, customer segments, seasons, and category prediction.")

st.sidebar.header("Filters")
date_range = st.sidebar.date_input(
    "Date range",
    value=(df["Date"].min().date(), df["Date"].max().date()),
    min_value=df["Date"].min().date(),
    max_value=df["Date"].max().date(),
)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range

gender_options = sorted(df["Gender"].dropna().unique().tolist())
category_options = sorted(df["Product Category"].dropna().unique().tolist())
selected_genders = st.sidebar.multiselect(
    "Gender", gender_options, default=gender_options
)
selected_categories = st.sidebar.multiselect(
    "Product category", category_options, default=category_options
)

filtered = df[
    df["Date"].dt.date.between(start_date, end_date)
    & df["Gender"].isin(selected_genders)
    & df["Product Category"].isin(selected_categories)
]

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

total_sales = filtered["Total Amount"].sum()
transaction_count = filtered["Transaction ID"].nunique()
average_purchase = (
    filtered.groupby("Transaction ID")["Total Amount"].sum().mean()
)
customer_count = filtered["Customer ID"].nunique()

metric_columns = st.columns(4)
metric_columns[0].metric("Total Sales (dataset units)", f"{total_sales:,.0f}")
metric_columns[1].metric("Transactions", f"{transaction_count:,}")
metric_columns[2].metric("Average Purchase (dataset units)", f"{average_purchase:,.2f}")
metric_columns[3].metric("Customers", f"{customer_count:,}")

overview_tab, customer_tab, seasonal_tab, model_tab, statistics_tab = st.tabs(
    [
        "Overview",
        "Customer Analysis",
        "Seasonal Analysis",
        "Model Results",
        "Statistical Tests",
    ]
)

with overview_tab:
    monthly_sales = (
        filtered.assign(Month=filtered["Date"].dt.to_period("M"))
        .groupby("Month", as_index=False)
        .agg(Sales=("Total Amount", "sum"))
    )
    monthly_sales["Month"] = monthly_sales["Month"].astype(str)

    category_performance = (
        filtered.groupby("Product Category")
        .agg(
            Sales=("Total Amount", "sum"),
            UnitsSold=("Quantity", "sum"),
            Transactions=("Transaction ID", "nunique"),
            AveragePurchase=("Total Amount", "mean"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly Sales Trend")
        st.plotly_chart(
            px.line(
                monthly_sales,
                x="Month",
                y="Sales",
                markers=True,
                labels={"Sales": "Sales (dataset units)"},
            ),
            width="stretch",
        )
    with right:
        st.subheader("Sales by Product Category")
        st.plotly_chart(
            px.bar(
                category_performance,
                x="Product Category",
                y="Sales",
                labels={"Sales": "Sales (dataset units)"},
            ),
            width="stretch",
        )
    st.subheader("Category Performance")
    st.dataframe(category_performance, hide_index=True, width="stretch")

with customer_tab:
    gender_category = (
        filtered.groupby(["Gender", "Product Category"], as_index=False)
        .agg(UnitsSold=("Quantity", "sum"))
    )
    age_category = (
        filtered.groupby(["AgeGroup", "Product Category"], observed=True, as_index=False)
        .agg(UnitsSold=("Quantity", "sum"))
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Units Sold by Gender and Category")
        st.plotly_chart(
            px.bar(
                gender_category,
                x="Gender",
                y="UnitsSold",
                color="Product Category",
                barmode="group",
            ),
            width="stretch",
        )
    with right:
        st.subheader("Units Sold by Age Group and Category")
        st.plotly_chart(
            px.bar(
                age_category,
                x="AgeGroup",
                y="UnitsSold",
                color="Product Category",
                barmode="group",
                category_orders={"AgeGroup": AGE_LABELS},
            ),
            width="stretch",
        )

with seasonal_tab:
    seasonal_sales = (
        filtered.groupby(["Season", "Product Category"], as_index=False)
        .agg(UnitsSold=("Quantity", "sum"))
    )
    season_order = [
        "Winter (Dec-Feb)",
        "Spring (Mar-May)",
        "Summer (Jun-Aug)",
        "Fall (Sep-Nov)",
    ]
    st.subheader("Units Sold by Season and Category")
    st.plotly_chart(
        px.bar(
            seasonal_sales,
            x="Season",
            y="UnitsSold",
            color="Product Category",
            barmode="group",
            category_orders={"Season": season_order},
        ),
        width="stretch",
    )

with model_tab:
    st.subheader("Product Category Prediction")
    st.caption(
        "The model predicts categories from age, gender, and season. "
        "It does not recommend individual products."
    )
    model_metrics, confusion_matrix_df = evaluate_model(df)
    st.dataframe(
        model_metrics.style.format({"Accuracy": "{:.3f}", "Macro F1": "{:.3f}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption("Evaluation uses a stratified 80/20 train-test split on the full dataset.")
    st.plotly_chart(
        px.imshow(
            confusion_matrix_df,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            title="Random Forest Confusion Matrix",
            color_continuous_scale="Blues",
        ),
        width="stretch",
    )

with statistics_tab:
    st.subheader("Statistical Test Results")
    st.caption(
        "Tests use the full dataset, independent of sidebar filters. "
        "P-values use an unadjusted 0.05 significance level."
    )
    (
        statistical_results,
        gender_category_table,
        age_category_table,
        transaction_amounts,
        age_amount_summary,
        expected_count_mins,
    ) = analyze_statistics(df)

    st.dataframe(
        statistical_results.style.format(
            {
                "Statistic": "{:.3f}",
                "PValue": "{:.4g}",
                "EffectSize": "{:.3f}",
                "MinExpectedCount": "{:.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    if any(value < 5 for value in expected_count_mins):
        st.warning(
            "At least one chi-square test has an expected cell count below 5; "
            "interpret its p-value cautiously."
        )
    st.caption(
        "A non-significant result means the data did not provide sufficient "
        "evidence of a difference; it does not prove that no difference exists."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Gender vs Product Category**")
        st.dataframe(gender_category_table, width="stretch")
    with right:
        st.markdown("**Age Group vs Product Category**")
        st.dataframe(age_category_table, width="stretch")

    st.markdown("**Purchase Amount Distribution by Age Group**")
    st.dataframe(age_amount_summary, hide_index=True, width="stretch")
    st.plotly_chart(
        px.box(
            transaction_amounts,
            x="AgeGroup",
            y="PurchaseAmount",
            points="outliers",
            category_orders={"AgeGroup": AGE_LABELS},
            title="Purchase Amount by Age Group",
        ),
        width="stretch",
    )

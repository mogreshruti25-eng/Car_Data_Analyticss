
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Car Data Analytics",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cars_dataset.csv"
OUTPUT_DIR = BASE_DIR / "output"


# =========================================================
# 2. BLACK AND BLUE THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #080D18;
    color: #EAF2FF;
}

[data-testid="stSidebar"] {
    background-color: #0D1729;
    border-right: 1px solid #1D3557;
}

[data-testid="stHeader"] {
    background-color: #080D18;
}

h1, h2, h3, h4, p, label {
    color: #EAF2FF !important;
}

.main-title {
    color: #60A5FA;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: 1px;
}

.subtitle {
    color: #94A3B8;
    font-size: 15px;
}

.metric-card {
    background-color: #111E35;
    border: 1px solid #1D4ED8;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}

.metric-label {
    color: #94A3B8;
    font-size: 13px;
}

.metric-value {
    color: #60A5FA;
    font-size: 23px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background-color: #111E35;
    border: 1px solid #1D3557;
    padding: 13px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label {
    color: #94A3B8 !important;
}

div[data-testid="stMetricValue"] {
    color: #60A5FA !important;
}

.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton button:hover {
    background-color: #1D4ED8;
    color: white;
}

hr {
    border-color: #1D3557;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH, low_memory=False)


def get_numeric_columns(data):
    return data.select_dtypes(include=np.number).columns.tolist()


def get_category_columns(data):
    return data.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()


def find_csv(folder, keywords):
    if not folder.exists():
        return None

    for file in folder.rglob("*.csv"):
        filename = file.stem.lower()

        if all(word.lower() in filename for word in keywords):
            try:
                return pd.read_csv(file, low_memory=False)
            except Exception:
                continue

    return None


def find_image(folder, filename):
    if not folder.exists():
        return None

    for file in folder.rglob("*"):
        if file.is_file() and file.name.lower() == filename.lower():
            return file

    return None


def show_small_image(path, caption, width=550):
    """Display images at a controlled, smaller size."""
    if path is not None and Path(path).exists():
        st.image(
            str(path),
            caption=caption,
            width=width
        )
    else:
        st.warning(f"Image not found: {caption}")


def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="#080D18",
        plot_bgcolor="#111E35",
        font=dict(color="#EAF2FF"),
        title_font=dict(color="#60A5FA"),
        margin=dict(l=30, r=25, t=55, b=35),
        legend=dict(font=dict(color="#EAF2FF"))
    )

    fig.update_xaxes(gridcolor="#263B5B")
    fig.update_yaxes(gridcolor="#263B5B")

    return fig


# =========================================================
# 4. LOAD DATASET
# =========================================================

try:
    df = load_dataset()

except Exception as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.info(
        "Check that cars_dataset.csv is inside the dataset folder."
    )
    st.stop()


# =========================================================
# 5. SIDEBAR
# =========================================================

st.sidebar.markdown(
    "<h2 style='color:#60A5FA;'>🚘 CAR ANALYTICS</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("DATA ANALYTICS PROJECT")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Data Overview",
        "Practical 01 - Data Warehouse",
        "Practical 02 - OLAP",
        "Practical 03 - Data Wrangling",
        "Practical 04 - Regression",
        "Practical 05 - FP-Growth",
        "Practical 06 - Classification"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("CAR DATA ANALYTICS PROJECT")


# =========================================================
# 6. HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<div class="main-title">CAR DATA ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Data Warehouse | OLAP | Data Wrangling | Regression | '
        'FP-Growth | Classification'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("## Project Overview")

    st.write("""
    This project focuses on analyzing car data using different
    data analytics and machine learning techniques.

    It includes data warehouse design, OLAP operations,
    data cleaning, regression analysis, frequent pattern mining
    and classification.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Columns", f"{len(df.columns):,}")
    col3.metric(
        "Missing Values",
        f"{int(df.isna().sum().sum()):,}"
    )

    st.markdown("---")
    st.markdown("## Project Practicals")

    practical_names = [
        "Data Warehouse",
        "OLAP Operations",
        "Data Wrangling",
        "Regression Analysis",
        "FP-Growth Algorithm",
        "Classification"
    ]

    cols = st.columns(3)

    for i, name in enumerate(practical_names):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">PRACTICAL {i+1}</div>
                    <div class="metric-value">{name}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# 7. DATA OVERVIEW
# =========================================================

elif page == "Data Overview":

    st.markdown(
        '<div class="main-title">DATA OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the structure, quality and important patterns "
        "in the car dataset."
    )

    st.markdown("---")
    st.markdown("## Dataset Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", f"{len(df.columns):,}")
    c3.metric("Numeric Columns", len(get_numeric_columns(df)))
    c4.metric("Categorical Columns", len(get_category_columns(df)))

    st.markdown("---")
    st.markdown("## Dataset Structure")

    c1, c2 = st.columns(2)

    c1.metric("Total Cells", f"{df.size:,}")
    c2.metric("Duplicate Records", f"{int(df.duplicated().sum()):,}")

    st.markdown("---")
    st.markdown("## Missing Values Overview")

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(
        ascending=False
    ).head(15)

    if not missing.empty:

        missing_df = missing.reset_index()
        missing_df.columns = ["Column", "Missing Values"]

        fig = px.bar(
            missing_df,
            x="Column",
            y="Missing Values",
            title="Top 15 Columns with Missing Values",
            color="Missing Values",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            key="overview_missing"
        )

    else:
        st.success("The dataset contains no missing values.")

    st.markdown("---")
    st.markdown("## Car Price Distribution")

    if "current_market_price" in df.columns:

        price_data = df["current_market_price"].dropna()

        fig = px.histogram(
            price_data,
            x="current_market_price",
            nbins=40,
            title="Distribution of Car Market Prices",
            color_discrete_sequence=["#3B82F6"]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            key="overview_price"
        )

    else:
        st.info("Car price column is not available.")

    st.markdown("---")
    st.markdown("## Numeric Feature Correlation")

    numeric_data = df.select_dtypes(include=np.number)

    if len(numeric_data.columns) >= 2:

        # Limit the heatmap to the first 15 numeric columns
        numeric_data = numeric_data.iloc[:, :15]
        correlation = numeric_data.corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            title="Correlation Heatmap",
            color_continuous_scale="Blues",
            aspect="auto"
        )

        st.plotly_chart(
            style_chart(fig, 450),
            use_container_width=True,
            key="overview_correlation"
        )

    else:
        st.info("At least two numeric columns are required.")


# =========================================================
# 8. PRACTICAL 01 - DATA WAREHOUSE
# =========================================================

elif page == "Practical 01 - Data Warehouse":

    st.markdown(
        '<div class="main-title">DATA WAREHOUSE</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Designing a data warehouse to organize and analyze car data."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    A Data Warehouse is a centralized system used to store and
    analyze large amounts of structured data from different sources.

    A Star Schema is a data warehouse design consisting of one
    central Fact Table connected to multiple Dimension Tables.

    The Fact Table stores measurable values, while Dimension Tables
    store descriptive information about the data.

    Data Marts are smaller sections of a data warehouse created
    for specific analytical purposes.
    """)

    st.markdown("---")

    practical_dir = OUTPUT_DIR / "practical_01"

    st.markdown("## Star Schema")

    star_image = find_image(
        practical_dir,
        "star_schema.png"
    )

    show_small_image(
        star_image,
        "Star Schema Diagram",
        width=550
    )

    st.markdown("---")
    st.markdown("## Data Mart Architecture")

    mart_image = find_image(
        practical_dir,
        "data_mart_architecture.png"
    )

    show_small_image(
        mart_image,
        "Data Mart Architecture",
        width=550
    )

    st.markdown("---")
    st.markdown("## Warehouse Summary")

    summary = find_csv(
        practical_dir,
        ["warehouse", "summary"]
    )

    if summary is None:
        summary = find_csv(
            practical_dir,
            ["data_mart", "summary"]
        )

    if summary is not None and not summary.empty:

        numeric = get_numeric_columns(summary)
        categories = get_category_columns(summary)

        if numeric and categories:

            fig = px.bar(
                summary,
                x=categories[0],
                y=numeric[0],
                title="Warehouse Summary",
                color_discrete_sequence=["#3B82F6"]
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
                key="p1_summary"
            )

        else:
            st.info("Summary file has no suitable chart columns.")

    else:
        st.info("Warehouse summary file was not found.")


# =========================================================
# 9. PRACTICAL 02 - OLAP
# =========================================================

elif page == "Practical 02 - OLAP":

    st.markdown(
        '<div class="main-title">OLAP OPERATIONS</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the car dataset using different OLAP operations."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    OLAP stands for Online Analytical Processing. It is used
    to analyze data from different perspectives and dimensions.

    The five major OLAP operations are:

    - Roll-up: Summarizes detailed data.
    - Drill-down: Displays more detailed information.
    - Slice: Selects one specific dimension value.
    - Dice: Filters data using multiple conditions.
    - Pivot: Rotates data to view it from another perspective.

    These operations help users understand patterns and trends
    in the car dataset.
    """)

    st.markdown("---")

    categories = get_category_columns(df)
    numeric = get_numeric_columns(df)

    if not categories or not numeric:
        st.warning("Dataset needs categorical and numeric columns.")
        st.stop()

    preferred_measure = (
        "current_market_price"
        if "current_market_price" in numeric
        else numeric[0]
    )

    preferred_dimension = (
        "make" if "make" in categories else categories[0]
    )

    dimension = st.selectbox(
        "Choose Dimension",
        categories,
        index=categories.index(preferred_dimension),
        key="p2_dimension"
    )

    measure = st.selectbox(
        "Choose Measure",
        numeric,
        index=numeric.index(preferred_measure),
        key="p2_measure"
    )

    operation = st.selectbox(
        "Choose OLAP Operation",
        ["Roll-up", "Drill-down", "Slice", "Dice", "Pivot"],
        key="p2_operation"
    )

    work = df.copy()

    if operation == "Roll-up":

        result = (
            work.groupby(dimension)[measure]
            .mean()
            .reset_index()
            .sort_values(measure, ascending=False)
            .head(15)
        )

        fig = px.bar(
            result,
            x=dimension,
            y=measure,
            title=f"Roll-up: Average {measure} by {dimension}",
            color_discrete_sequence=["#3B82F6"]
        )

    elif operation == "Drill-down":

        if "model" in categories and dimension != "model":

            selected_value = st.selectbox(
                f"Select {dimension}",
                work[dimension].dropna().unique(),
                key="p2_drill_value"
            )

            filtered = work[work[dimension] == selected_value]

            result = (
                filtered.groupby("model")[measure]
                .mean()
                .reset_index()
                .sort_values(measure, ascending=False)
                .head(15)
            )

            fig = px.bar(
                result,
                x="model",
                y=measure,
                title=f"Drill-down: Models in {selected_value}",
                color_discrete_sequence=["#3B82F6"]
            )

        else:

            result = (
                work.groupby(dimension)[measure]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                result,
                x=dimension,
                y=measure,
                title="Drill-down",
                color_discrete_sequence=["#3B82F6"]
            )

    elif operation == "Slice":

        if "fuel_type" in categories:

            fuel = st.selectbox(
                "Select Fuel Type",
                work["fuel_type"].dropna().unique(),
                key="p2_slice_fuel"
            )

            filtered = work[work["fuel_type"] == fuel]

        else:
            filtered = work

        result = (
            filtered.groupby(dimension)[measure]
            .mean()
            .reset_index()
            .sort_values(measure, ascending=False)
            .head(15)
        )

        fig = px.bar(
            result,
            x=dimension,
            y=measure,
            title="Slice: Selected Data",
            color_discrete_sequence=["#3B82F6"]
        )

    elif operation == "Dice":

        filtered = work.copy()

        if "fuel_type" in categories:

            fuel_values = filtered[
                "fuel_type"
            ].dropna().unique()

            chosen_fuel = st.multiselect(
                "Choose Fuel Types",
                fuel_values,
                default=list(fuel_values[:2]),
                key="p2_dice_fuel"
            )

            if chosen_fuel:
                filtered = filtered[
                    filtered["fuel_type"].isin(chosen_fuel)
                ]

        if "region" in categories:

            region_values = filtered[
                "region"
            ].dropna().unique()

            chosen_region = st.multiselect(
                "Choose Regions",
                region_values,
                default=list(region_values[:2]),
                key="p2_dice_region"
            )

            if chosen_region:
                filtered = filtered[
                    filtered["region"].isin(chosen_region)
                ]

        result = (
            filtered.groupby(dimension)[measure]
            .mean()
            .reset_index()
            .sort_values(measure, ascending=False)
            .head(15)
        )

        fig = px.bar(
            result,
            x=dimension,
            y=measure,
            title="Dice: Filtered Data",
            color_discrete_sequence=["#3B82F6"]
        )

    else:

        other_dimensions = [
            c for c in categories if c != dimension
        ]

        if not other_dimensions:
            st.warning("A second categorical dimension is required.")
            st.stop()

        second_dimension = st.selectbox(
            "Choose Second Dimension",
            other_dimensions,
            key="p2_pivot_dimension"
        )

        result = pd.pivot_table(
            work,
            index=dimension,
            columns=second_dimension,
            values=measure,
            aggfunc="mean"
        ).fillna(0)

        result = result.head(12)

        fig = px.imshow(
            result,
            title="Pivot: OLAP Pivot View",
            color_continuous_scale="Blues",
            aspect="auto"
        )

    st.plotly_chart(
        style_chart(fig, 430),
        use_container_width=True,
        key="p2_olap_chart"
    )


# =========================================================
# 10. PRACTICAL 03 - DATA WRANGLING
# =========================================================

elif page == "Practical 03 - Data Wrangling":

    st.markdown(
        '<div class="main-title">DATA WRANGLING</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Cleaning and preparing the car dataset for analysis."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    Data Wrangling is the process of cleaning and transforming
    raw data into a useful format for analysis.

    Missing values are identified and handled using suitable
    cleaning techniques. Duplicate records are removed to avoid
    repeated information.

    The final cleaned dataset is more consistent, accurate and
    suitable for further analysis and machine learning.
    """)

    st.markdown("---")

    practical_dir = OUTPUT_DIR / "practical_03"

    cleaned = find_csv(
        practical_dir,
        ["cleaned", "dataset"]
    )

    if cleaned is None:
        cleaned = find_csv(practical_dir, ["cleaned"])

    if cleaned is None:
        cleaned = find_csv(practical_dir, ["final", "dataset"])

    # MISSING VALUES
    st.markdown("## 1. Missing Values Before vs After")

    missing_before = df.isna().sum()

    if cleaned is not None:
        missing_after = cleaned.isna().sum()
    else:
        missing_after = missing_before.copy()

    missing_comparison = pd.DataFrame({
        "Before": missing_before,
        "After": missing_after.reindex(
            missing_before.index,
            fill_value=0
        )
    })

    missing_comparison = missing_comparison[
        missing_comparison["Before"] > 0
    ].sort_values("Before", ascending=False).head(20)

    if not missing_comparison.empty:

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=missing_comparison.index,
            y=missing_comparison["Before"],
            name="Before",
            marker_color="#2563EB"
        ))

        fig.add_trace(go.Bar(
            x=missing_comparison.index,
            y=missing_comparison["After"],
            name="After",
            marker_color="#38BDF8"
        ))

        fig.update_layout(
            barmode="group",
            title="Missing Values Before and After Cleaning",
            xaxis_title="Columns",
            yaxis_title="Missing Values"
        )

        st.plotly_chart(
            style_chart(fig, 400),
            use_container_width=True,
            key="p3_missing"
        )

    else:
        st.success("No missing values found in the original dataset.")

    st.markdown("---")

    # DUPLICATE REPORT
    st.markdown("## 2. Duplicate Report")

    duplicates_before = int(df.duplicated().sum())

    if cleaned is not None:
        duplicates_after = int(cleaned.duplicated().sum())
    else:
        duplicates_after = duplicates_before

    c1, c2 = st.columns(2)

    c1.metric("Duplicates Before Cleaning", duplicates_before)
    c2.metric("Duplicates After Cleaning", duplicates_after)

    duplicate_data = pd.DataFrame({
        "Stage": ["Before", "After"],
        "Duplicates": [duplicates_before, duplicates_after]
    })

    fig = px.bar(
        duplicate_data,
        x="Stage",
        y="Duplicates",
        color="Stage",
        title="Duplicate Records Before and After Cleaning",
        color_discrete_sequence=["#2563EB", "#38BDF8"]
    )

    st.plotly_chart(
        style_chart(fig, 330),
        use_container_width=True,
        key="p3_duplicates"
    )

    st.markdown("---")

    # FINAL CLEANED DATASET
    st.markdown("## 3. Final Cleaned Dataset")

    if cleaned is not None:

        st.success(
            f"Cleaned dataset loaded: {len(cleaned):,} rows "
            f"and {len(cleaned.columns):,} columns."
        )

        st.dataframe(
            cleaned.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption("Preview of the first 10 rows only.")

    else:

        st.warning(
            "Cleaned dataset was not found in output/practical_03. "
            "Check the cleaned CSV filename."
        )


# =========================================================
# 11. PRACTICAL 04 - REGRESSION
# =========================================================

elif page == "Practical 04 - Regression":

    st.markdown(
        '<div class="main-title">REGRESSION ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Predicting car prices using regression algorithms."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    Regression is a supervised machine learning technique used
    to predict continuous numerical values.

    Simple Linear Regression uses one independent variable
    to predict a dependent variable.

    Multiple Linear Regression uses two or more independent
    variables to predict the target value.

    In this practical, Linear Regression, Decision Tree Regression
    and Random Forest Regression are compared to identify the
    model that performs best for predicting car prices.
    """)

    st.markdown("---")

    target = "current_market_price"

    if target not in df.columns:
        st.error("The dataset must contain current_market_price.")
        st.stop()

    numeric = [
        c for c in get_numeric_columns(df)
        if c != target
    ]

    if not numeric:
        st.error("No numeric predictor columns found.")
        st.stop()

    regression_df = df.sample(
        min(len(df), 12000),
        random_state=42
    ).copy()

    # SIMPLE LINEAR REGRESSION
    st.markdown("## 1. Simple Linear Regression")

    preferred_x = (
        "fuel_efficiency_kmpl"
        if "fuel_efficiency_kmpl" in numeric
        else numeric[0]
    )

    simple_x = st.selectbox(
        "Select Independent Variable",
        numeric,
        index=numeric.index(preferred_x),
        key="p4_simple_x"
    )

    simple_data = regression_df[[simple_x, target]].dropna()

    if len(simple_data) >= 10:

        X_simple = simple_data[[simple_x]]
        y_simple = simple_data[target]

        simple_model = LinearRegression()
        simple_model.fit(X_simple, y_simple)

        predictions = simple_model.predict(X_simple)

        fig = px.scatter(
            simple_data,
            x=simple_x,
            y=target,
            opacity=0.45,
            title="Simple Linear Regression",
            color_discrete_sequence=["#38BDF8"]
        )

        order = np.argsort(simple_data[simple_x].values)

        fig.add_trace(go.Scatter(
            x=simple_data[simple_x].values[order],
            y=predictions[order],
            mode="lines",
            name="Regression Line",
            line=dict(color="#2563EB", width=3)
        ))

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            key="p4_simple_chart"
        )

        st.metric(
            "Simple Regression R² Score",
            f"{r2_score(y_simple, predictions):.3f}"
        )

    else:
        st.warning("Not enough valid records for simple regression.")

    st.markdown("---")

    # MULTIPLE LINEAR REGRESSION
    st.markdown("## 2. Multiple Linear Regression")

    default_features = [
        c for c in [
            "fuel_efficiency_kmpl",
            "model_year",
            "odometer_km",
            "overall_condition_score"
        ]
        if c in numeric
    ]

    if not default_features:
        default_features = numeric[:3]

    multiple_features = st.multiselect(
        "Select Independent Variables",
        numeric,
        default=default_features,
        key="p4_multiple_features"
    )

    if multiple_features:

        multi_data = regression_df[
            multiple_features + [target]
        ].dropna()

        if len(multi_data) >= 20:

            X_multi = multi_data[multiple_features]
            y_multi = multi_data[target]

            X_train, X_test, y_train, y_test = train_test_split(
                X_multi,
                y_multi,
                test_size=0.2,
                random_state=42
            )

            multi_model = LinearRegression()
            multi_model.fit(X_train, y_train)

            multi_pred = multi_model.predict(X_test)

            c1, c2 = st.columns(2)

            c1.metric(
                "Multiple Regression R²",
                f"{r2_score(y_test, multi_pred):.3f}"
            )

            c2.metric(
                "RMSE",
                f"{np.sqrt(mean_squared_error(y_test, multi_pred)):,.2f}"
            )

            fig = px.scatter(
                x=y_test,
                y=multi_pred,
                labels={
                    "x": "Actual Price",
                    "y": "Predicted Price"
                },
                title="Multiple Regression: Actual vs Predicted",
                color_discrete_sequence=["#38BDF8"]
            )

            min_val = min(y_test.min(), multi_pred.min())
            max_val = max(y_test.max(), multi_pred.max())

            fig.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Perfect Prediction",
                line=dict(color="#2563EB", dash="dash")
            ))

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
                key="p4_multiple_chart"
            )

        else:
            st.warning("Not enough complete records for multiple regression.")

    else:
        st.info("Select at least one independent variable.")

    st.markdown("---")

    # THREE MODEL COMPARISON
    st.markdown("## 3. Comparison of Three Regression Models")

    comparison_features = (
        multiple_features
        if multiple_features
        else default_features
    )

    if comparison_features:

        model_data = regression_df[
            comparison_features + [target]
        ].dropna()

        if len(model_data) >= 30:

            X = model_data[comparison_features]
            y = model_data[target]

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            models = {
                "Linear Regression": LinearRegression(),

                "Decision Tree": DecisionTreeRegressor(
                    max_depth=8,
                    random_state=42
                ),

                "Random Forest": RandomForestRegressor(
                    n_estimators=100,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1
                )
            }

            results = []

            for name, model in models.items():

                model.fit(X_train, y_train)
                pred = model.predict(X_test)

                results.append({
                    "Model": name,
                    "R² Score": r2_score(y_test, pred),
                    "RMSE": np.sqrt(
                        mean_squared_error(y_test, pred)
                    )
                })

            results_df = pd.DataFrame(results)

            fig = px.bar(
                results_df,
                x="Model",
                y="R² Score",
                color="Model",
                title="Comparison of Three Regression Models",
                color_discrete_sequence=[
                    "#2563EB",
                    "#38BDF8",
                    "#60A5FA"
                ],
                text_auto=".3f"
            )

            st.plotly_chart(
                style_chart(fig, 380),
                use_container_width=True,
                key="p4_model_comparison"
            )

            best_model = results_df.sort_values(
                "R² Score",
                ascending=False
            ).iloc[0]

            st.success(
                f"Best model based on R² Score: {best_model['Model']}"
            )

        else:
            st.warning("Not enough complete records for model comparison.")


# =========================================================
# 12. PRACTICAL 05 - FP-GROWTH
# =========================================================

elif page == "Practical 05 - FP-Growth":

    st.markdown(
        '<div class="main-title">FP-GROWTH ALGORITHM</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Discover frequent patterns and relationships in car data."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    FP-Growth stands for Frequent Pattern Growth. It is a data
    mining algorithm used to discover frequently occurring
    patterns in transactional data.

    It uses an FP-Tree (Frequent Pattern Tree) to store
    transaction information in a compact structure.

    The algorithm identifies frequent itemsets without
    generating candidate itemsets like the Apriori algorithm.

    Association rules help identify relationships between
    frequently occurring items. Support, confidence and lift
    are used to evaluate these rules.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # FP-GROWTH ALGORITHM STRUCTURE
    # -----------------------------------------------------

    st.markdown("## 1. FP-Growth Algorithm Structure")

    fp_tree = """
    digraph FPGrowth {

        graph [
            bgcolor="#080D18",
            rankdir=TB,
            nodesep=0.25,
            ranksep=0.35,
            size="7,4"
        ];

        node [
            shape=box,
            style="rounded,filled",
            color="#3B82F6",
            fillcolor="#11294A",
            fontcolor="white",
            fontname="Arial",
            fontsize=10,
            penwidth=1.5,
            margin="0.15,0.08"
        ];

        edge [
            color="#60A5FA"
        ];

        A [label="Transaction Database"];
        B [label="Find Frequent Items"];
        C [label="Sort by Frequency"];
        D [label="Build FP-Tree"];
        E [label="Header Table"];
        F [label="Conditional Pattern Base"];
        G [label="Conditional FP-Tree"];
        H [label="Frequent Itemsets"];

        A -> B;
        B -> C;
        C -> D;
        D -> E;
        E -> F;
        F -> G;
        G -> H;
    }
    """

    st.graphviz_chart(
        fp_tree,
        use_container_width=True,
        height=350
    )

    st.caption(
        "Flow of the FP-Growth algorithm from transaction data "
        "to frequent itemsets."
    )

    st.markdown("---")

    # -----------------------------------------------------
    # PREPARE TRANSACTIONS
    # -----------------------------------------------------

    st.markdown("## 2. Frequent Itemsets")

    st.write(
        "The chart below shows the most frequent item combinations "
        "identified from categorical car attributes."
    )

    try:

        from mlxtend.preprocessing import TransactionEncoder
        from mlxtend.frequent_patterns import fpgrowth, association_rules

        possible_columns = [
            "body_type",
            "vehicle_class",
            "fuel_type",
            "engine_type",
            "transmission_type",
            "drivetrain",
            "region",
            "seller_type"
        ]

        selected_columns = [
            c for c in possible_columns if c in df.columns
        ]

        if len(selected_columns) < 2:

            st.warning(
                "At least two categorical car attributes are needed "
                "to create FP-Growth transactions."
            )

        else:

            support_value = st.slider(
                "Minimum Support",
                min_value=0.01,
                max_value=0.50,
                value=0.05,
                step=0.01,
                key="p5_support"
            )

            transaction_limit = st.select_slider(
                "Transaction Sample Size",
                options=[500, 1000, 2000, 3000, 5000],
                value=2000,
                key="p5_sample_size"
            )

            # Use only selected categorical attributes
            transaction_df = df[
                selected_columns
            ].dropna(how="all")

            transaction_df = transaction_df.sample(
                min(len(transaction_df), transaction_limit),
                random_state=42
            )

            transactions = []

            for _, row in transaction_df.iterrows():

                items = []

                for column in selected_columns:

                    value = row[column]

                    if pd.notna(value):
                        items.append(
                            f"{column}={str(value).strip()}"
                        )

                # Need at least two items per transaction
                if len(items) >= 2:
                    transactions.append(items)

            if not transactions:

                st.warning(
                    "No valid transactions could be created "
                    "from the selected columns."
                )

            else:

                encoder = TransactionEncoder()

                encoded_array = encoder.fit(
                    transactions
                ).transform(transactions)

                basket = pd.DataFrame(
                    encoded_array,
                    columns=encoder.columns_
                )

                with st.spinner("Mining frequent itemsets..."):

                    frequent_items = fpgrowth(
                        basket,
                        min_support=support_value,
                        use_colnames=True,
                        max_len=3
                    )

                if frequent_items.empty:

                    st.warning(
                        "No frequent itemsets found. "
                        "Try lowering the minimum support."
                    )

                else:

                    frequent_items["Itemset"] = (
                        frequent_items["itemsets"]
                        .apply(
                            lambda x: " + ".join(sorted(list(x)))
                        )
                    )

                    frequent_items = frequent_items.sort_values(
                        "support",
                        ascending=False
                    )

                    # SUPPORT GRAPH
                    st.markdown("### Frequent Itemsets by Support")

                    chart_items = frequent_items.head(12).copy()

                    fig = px.bar(
                        chart_items.sort_values("support"),
                        x="support",
                        y="Itemset",
                        orientation="h",
                        title="Top Frequent Itemsets",
                        color="support",
                        color_continuous_scale="Blues"
                    )

                    st.plotly_chart(
                        style_chart(fig, 430),
                        use_container_width=True,
                        key="p5_itemsets"
                    )

                    st.caption(
                        "Support represents the proportion of transactions "
                        "containing an itemset."
                    )

                    st.markdown("---")

                    # ASSOCIATION RULES
                    st.markdown("## 3. Association Rules")

                    if len(frequent_items) >= 2:

                        try:

                            rules = association_rules(
                                frequent_items,
                                metric="confidence",
                                min_threshold=0.1
                            )

                        except Exception:
                            rules = pd.DataFrame()

                        if not rules.empty:

                            rules["Rule"] = rules.apply(
                                lambda row:
                                " + ".join(sorted(list(row["antecedents"])))
                                + "  →  "
                                + " + ".join(sorted(list(row["consequents"]))),
                                axis=1
                            )

                            rules = rules.replace(
                                [np.inf, -np.inf],
                                np.nan
                            ).dropna(
                                subset=[
                                    "support",
                                    "confidence",
                                    "lift"
                                ]
                            )

                            if not rules.empty:

                                # SUPPORT VS CONFIDENCE VS LIFT
                                st.markdown(
                                    "### Support vs Confidence vs Lift"
                                )

                                rules_chart = rules.sort_values(
                                    "confidence",
                                    ascending=False
                                ).head(30)

                                fig = px.scatter(
                                    rules_chart,
                                    x="support",
                                    y="confidence",
                                    size="lift",
                                    color="lift",
                                    hover_name="Rule",
                                    title="Association Rule Analysis",
                                    color_continuous_scale="Blues",
                                    size_max=28
                                )

                                st.plotly_chart(
                                    style_chart(fig, 430),
                                    use_container_width=True,
                                    key="p5_rules"
                                )

                                st.caption(
                                    "Each point represents an association rule. "
                                    "Larger points indicate higher lift."
                                )

                                # TOP RULES BY LIFT
                                st.markdown("### Top Association Rules")

                                top_rules = rules.sort_values(
                                    "lift",
                                    ascending=False
                                ).head(10)

                                fig = px.bar(
                                    top_rules.sort_values("lift"),
                                    x="lift",
                                    y="Rule",
                                    orientation="h",
                                    title="Top Rules by Lift",
                                    color="lift",
                                    color_continuous_scale="Blues"
                                )

                                st.plotly_chart(
                                    style_chart(fig, 400),
                                    use_container_width=True,
                                    key="p5_lift"
                                )

                            else:

                                st.info(
                                    "No valid association rules were found. "
                                    "Try reducing minimum support."
                                )

                        else:

                            st.info(
                                "No association rules were generated. "
                                "Try reducing minimum support."
                            )

                    else:

                        st.info(
                            "Not enough frequent itemsets to generate rules."
                        )

                    st.markdown("---")

                    # SUMMARY METRICS
                    st.markdown("## FP-Growth Summary")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Transactions Analyzed",
                        f"{len(transactions):,}"
                    )

                    c2.metric(
                        "Frequent Itemsets",
                        f"{len(frequent_items):,}"
                    )

                    c3.metric(
                        "Attributes Used",
                        len(selected_columns)
                    )

    except ImportError:

        st.warning(
            "FP-Growth graphs require mlxtend. "
            "Install it using: pip install mlxtend"
        )

    except Exception as error:

        st.error(
            f"FP-Growth could not be completed: {error}"
        )

    st.markdown("---")
    st.markdown("## Conclusion")

    st.write("""
    FP-Growth uses a compact FP-Tree structure to identify
    frequent itemsets. Support measures frequency, confidence
    measures rule reliability, and lift measures the strength
    of an association compared with random occurrence.
    """)


# =========================================================
# 13. PRACTICAL 06 - CLASSIFICATION
# =========================================================

elif page == "Practical 06 - Classification":

    st.markdown(
        '<div class="main-title">CLASSIFICATION</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Decision Tree Classification is used to classify cars "
        "into different price categories using vehicle features."
    )

    st.markdown("---")
    st.markdown("## Theory")

    st.write("""
    Classification is a supervised machine learning technique
    used to predict the category or class of a given data record.

    A Decision Tree is a tree-based classification algorithm
    that makes predictions using a sequence of decision rules.

    The tree consists of:

    - Root Node: The starting point of the tree.
    - Decision Nodes: Conditions used to split the data.
    - Branches: Outcomes of the decisions.
    - Leaf Nodes: Final predicted categories.

    In this practical, a Decision Tree Classifier is used to
    classify cars into different price categories.

    The model is evaluated using accuracy, a confusion matrix,
    class distribution and feature importance.
    """)

    st.markdown("---")
    st.markdown("## Classification Results")

    practical_dir = OUTPUT_DIR / "practical_06"

    # Display images in a compact 2 x 2 layout
    image_items = [
        (
            "01_confusion_matrix.png",
            "1. Confusion Matrix"
        ),
        (
            "02_class_distribution.png",
            "2. Class Distribution"
        ),
        (
            "03_feature_importance.png",
            "3. Feature Importance"
        ),
        (
            "04_decision_tree.png",
            "4. Decision Tree Structure"
        )
    ]

    for start in range(0, len(image_items), 2):

        col1, col2 = st.columns(2)

        for col, item in zip(
            [col1, col2],
            image_items[start:start + 2]
        ):

            filename, caption = item

            with col:

                st.markdown(f"### {caption}")

                image_path = find_image(
                    practical_dir,
                    filename
                )

                show_small_image(
                    image_path,
                    caption,
                    width=420
                )

    st.markdown("---")

    st.markdown("## Understanding the Results")

    st.write("""
    **Confusion Matrix:** Compares actual and predicted classes
    to identify correct predictions and errors.

    **Class Distribution:** Shows the number of records
    belonging to each price category.

    **Feature Importance:** Shows which vehicle attributes
    contribute most to classification decisions.

    **Decision Tree:** Displays the decision rules used
    to classify vehicles into different categories.
    """)

    st.markdown("---")
    st.markdown("## Conclusion")

    st.success("""
    The Decision Tree Classifier was used to classify cars into
    different price categories. The confusion matrix, class
    distribution, feature importance and decision tree structure
    help evaluate and understand the model's performance.
    """)


# =========================================================
# 14. FOOTER
# =========================================================

st.sidebar.markdown("---")
st.sidebar.caption("CAR DATA ANALYTICS | DATA SCIENCE PROJECT")

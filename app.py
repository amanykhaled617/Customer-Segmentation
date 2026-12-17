import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# ELEGANT DUSTY PINK THEME
# ==========================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #FFF8FA;
    color: #59434D;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F2DCE4;
}

[data-testid="stSidebar"] * {
    color: #70475A !important;
}

/* Main Titles */
h1, h2, h3 {
    color: #75465A !important;
    font-family: Georgia, serif;
}

p, label {
    color: #654D57;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #FFFFFF, #F8E5EB);
    border: 1px solid #E9C8D3;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0px 4px 12px rgba(150, 90, 115, 0.08);
}

[data-testid="stMetricLabel"] {
    color: #94677B !important;
}

[data-testid="stMetricValue"] {
    color: #75465A !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #C9829C;
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: bold;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #A85F7B;
    color: white !important;
    border: none;
}

/* Input Fields */
.stNumberInput input {
    background-color: white;
    border: 1px solid #E6BDCC;
    border-radius: 10px;
}

/* DataFrames */
[data-testid="stDataFrame"] {
    border: 1px solid #E9C8D3;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #E8C3D0;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #F2DCE4, #FBEAF0, #FFFFFF);
    padding: 32px;
    border-radius: 22px;
    margin-bottom: 25px;
    border: 1px solid #E9C8D3;
}

.hero h1 {
    color: #75465A;
    font-size: 34px;
    margin-bottom: 10px;
}

.hero p {
    color: #94677B;
    font-size: 16px;
}

/* Section Cards */
.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E9C8D3;
    margin-bottom: 15px;
}

/* Prediction */
.prediction-card {
    background: linear-gradient(120deg, #F4DCE5, #FFF0F5);
    border: 1px solid #DDA9BC;
    padding: 25px;
    border-radius: 18px;
    margin-top: 20px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD PROJECT FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model_files():
    model = joblib.load(BASE_DIR / "kmeans_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    return model, scaler


@st.cache_data
def load_customer_data():
    return pd.read_csv(BASE_DIR / "customer_segments.csv")


@st.cache_data
def load_project_info():
    with open(
        BASE_DIR / "preprocessing_info.json",
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


try:
    kmeans_model, scaler = load_model_files()
    customers = load_customer_data()
    project_info = load_project_info()

except Exception as error:
    st.error("Unable to load project files.")
    st.exception(error)
    st.stop()


# ==========================================
# SEGMENT NAMES
# ==========================================

SEGMENT_NAMES = {
    0: "Low-Value / Less Active",
    1: "High-Value / Active"
}


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>🌸 RFM Insights</h1>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### 💗 Navigation")

    page = st.radio(
        "Go to",
        [
            "Dashboard Overview",
            "Customer Prediction",
            "Customer Records",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### ⚙️ Model Information")

    st.write("**Algorithm:** K-Means")
    st.write(
        f"**Clusters:** {project_info['number_of_clusters']}"
    )

    st.write("**Features:**")
    st.caption("Recency • Frequency • Monetary")

    st.markdown("---")

    st.caption("Made with 💗 using Python & Streamlit")


# ==========================================
# CALCULATE STATISTICS
# ==========================================

total_customers = len(customers)

cluster_counts = (
    customers["Cluster"]
    .value_counts()
    .sort_index()
)

cluster_0_count = int(cluster_counts.get(0, 0))
cluster_1_count = int(cluster_counts.get(1, 0))


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🌸 Customer Segmentation Dashboard</h1>

    <p>
        Understand your customers, discover valuable segments,
        and make smarter business decisions.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# PAGE 1: DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.subheader("✨ Business Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "🌷 Low-Value Customers",
        f"{cluster_0_count:,}"
    )

    col3.metric(
        "💎 High-Value Customers",
        f"{cluster_1_count:,}"
    )

    st.markdown("---")

    st.subheader("📊 Customer Distribution")

    left, right = st.columns(2)

    distribution = (
        customers["Cluster"]
        .value_counts()
        .sort_index()
        .rename(index=SEGMENT_NAMES)
        .rename_axis("Customer Segment")
        .to_frame("Customers")
    )

    with left:

        st.markdown("#### Customer Segments")

        st.bar_chart(
            distribution,
            color="#C9829C",
            width="stretch"
        )

    with right:

        st.markdown("#### Segment Percentages")

        for cluster_id in [0, 1]:

            count = int(cluster_counts.get(cluster_id, 0))

            percentage = (
                count / total_customers * 100
                if total_customers else 0
            )

            st.markdown(
                f"""
                <div class="info-card">
                    <h4 style="color:#75465A;">
                        {SEGMENT_NAMES[cluster_id]}
                    </h4>
                    <h2 style="color:#C9829C;">
                        {percentage:.2f}%
                    </h2>
                    <p>{count:,} customers</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.subheader("💗 Cluster Profiles (RFM)")

    profile = customers.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Recency_Mean=("Recency", "mean"),
        Frequency_Mean=("Frequency", "mean"),
        Monetary_Mean=("Monetary", "mean"),
        Recency_Median=("Recency", "median"),
        Frequency_Median=("Frequency", "median"),
        Monetary_Median=("Monetary", "median")
    ).round(2)

    profile.index = [
        SEGMENT_NAMES[int(cluster_id)]
        for cluster_id in profile.index
    ]

    st.dataframe(
        profile,
        width="stretch"
    )

    st.caption(
        "Recency: Days since last purchase | "
        "Frequency: Number of invoices | "
        "Monetary: Total spending"
    )

    st.markdown("---")

    st.subheader("🌷 Business Insights")

    insight1, insight2 = st.columns(2)

    with insight1:

        st.markdown("""
        <div class="info-card">
            <h3>🌸 Low-Value Customers</h3>
            <p>
                These customers have lower purchase frequency
                and spending. Special offers and engagement
                campaigns may encourage repeat purchases.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with insight2:

        st.markdown("""
        <div class="info-card">
            <h3>💎 High-Value Customers</h3>
            <p>
                These customers purchase more frequently
                and generate higher revenue. Loyalty programs
                can help retain them.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# PAGE 2: CUSTOMER PREDICTION
# ==========================================

elif page == "Customer Prediction":

    st.subheader("💗 Predict a New Customer Segment")

    st.write(
        "Enter the customer's RFM values to discover "
        "which customer segment they belong to."
    )

    st.markdown("---")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                value=20,
                step=1
            )

        with col2:

            frequency = st.number_input(
                "Frequency (Invoices)",
                min_value=1,
                value=5,
                step=1
            )

        with col3:

            monetary = st.number_input(
                "Monetary (Total Spending)",
                min_value=0.01,
                value=1500.0,
                step=50.0
            )

        submitted = st.form_submit_button(
            "🌸 Predict Customer Segment",
            type="primary"
        )

    if submitted:

        new_customer = pd.DataFrame({
            "Recency": [float(recency)],
            "Frequency": [float(frequency)],
            "Monetary": [float(monetary)]
        })

        # Same preprocessing used during model training

        new_customer_log = np.log1p(new_customer)

        new_customer_scaled = scaler.transform(
            new_customer_log
        )

        predicted_cluster = int(
            kmeans_model.predict(new_customer_scaled)[0]
        )

        segment_name = SEGMENT_NAMES[predicted_cluster]

        st.markdown(
            f"""
            <div class="prediction-card">

                <h2 style="color:#75465A;">
                    🌷 Prediction Result
                </h2>

                <h1 style="color:#A85F7B;">
                    Cluster {predicted_cluster}
                </h1>

                <h3 style="color:#75465A;">
                    {segment_name}
                </h3>

            </div>
            """,
            unsafe_allow_html=True
        )

        if predicted_cluster == 0:

            st.info(
                "This customer belongs to the less active, "
                "lower-value segment based on the trained model."
            )

        else:

            st.success(
                "This customer belongs to the active, "
                "higher-value segment based on the trained model."
            )


# ==========================================
# PAGE 3: CUSTOMER RECORDS
# ==========================================

elif page == "Customer Records":

    st.subheader("👥 Customer Segmentation Records")

    st.write(
        "Explore the customers and their assigned clusters."
    )

    selected_cluster = st.selectbox(
        "Filter by Customer Segment",
        [
            "All Customers",
            "Cluster 0",
            "Cluster 1"
        ]
    )

    filtered_customers = customers.copy()

    if selected_cluster == "Cluster 0":

        filtered_customers = customers[
            customers["Cluster"] == 0
        ]

    elif selected_cluster == "Cluster 1":

        filtered_customers = customers[
            customers["Cluster"] == 1
        ]

    st.metric(
        "Displayed Customers",
        f"{len(filtered_customers):,}"
    )

    st.dataframe(
        filtered_customers,
        width="stretch"
    )

    csv_data = filtered_customers.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Customer Data",
        data=csv_data,
        file_name="customer_segments.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 4: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.subheader("🌸 About This Project")

    st.markdown("""
    <div class="info-card">

        <h3>Customer Segmentation Using K-Means</h3>

        <p>
            This project applies Machine Learning techniques
            to group customers according to their purchasing behavior.
        </p>

        <h4>📊 RFM Analysis</h4>

        <p>
            <b>Recency:</b> How recently a customer purchased.<br>
            <b>Frequency:</b> How often a customer purchases.<br>
            <b>Monetary:</b> How much a customer spends.
        </p>

        <h4>🤖 Machine Learning Model</h4>

        <p>
            K-Means Clustering is used to discover customer groups
            based on their RFM features.
        </p>

        <h4>⚙️ Preprocessing</h4>

        <p>
            Log Transformation (log1p) followed by StandardScaler.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("💗 Project Technologies")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "K-Means | Streamlit | Joblib"
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center; color:#A8798C;">
        🌸 Customer Segmentation Project |
        Powered by Machine Learning & K-Means 💗
    </p>
    """,
    unsafe_allow_html=True
)
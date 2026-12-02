from datetime import date
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="SmartCart | Customer Segmentation",
    page_icon="🛒",
    layout="wide",
)

REQUIRED_COLUMNS = {
    "ID",
    "Year_Birth",
    "Education",
    "Marital_Status",
    "Income",
    "Kidhome",
    "Teenhome",
    "Dt_Customer",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Complain",
    "Response",
}
SPENDING_COLUMNS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]


@st.cache_data(show_spinner=False)
def load_data(uploaded_content: bytes | None) -> pd.DataFrame:
    if uploaded_content is None:
        return pd.read_csv(Path(__file__).with_name("data.csv"))
    return pd.read_csv(BytesIO(uploaded_content))


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    customers = data.copy()
    customers["Income"] = customers["Income"].fillna(customers["Income"].median())
    customers["Age"] = date.today().year - customers["Year_Birth"]
    customers["Dt_Customer"] = pd.to_datetime(
        customers["Dt_Customer"], dayfirst=True, errors="coerce"
    )
    if customers["Dt_Customer"].isna().any():
        raise ValueError("Some Dt_Customer values could not be parsed as dates.")
    customers["Customer_Tenure_Days"] = (
        customers["Dt_Customer"].max() - customers["Dt_Customer"]
    ).dt.days
    customers["Total_Spending"] = customers[SPENDING_COLUMNS].sum(axis=1)
    customers["Total_Children"] = customers["Kidhome"] + customers["Teenhome"]
    customers["Education"] = customers["Education"].replace(
        {
            "Basic": "Undergraduate",
            "2n Cycle": "Undergraduate",
            "Graduation": "Graduate",
            "Master": "Postgraduate",
            "PhD": "Postgraduate",
        }
    )
    customers["Living_With"] = customers["Marital_Status"].replace(
        {
            "Married": "Partner",
            "Together": "Partner",
            "Single": "Alone",
            "Divorced": "Alone",
            "Widow": "Alone",
            "YOLO": "Alone",
            "Absurd": "Alone",
        }
    )

    customers = customers[
        (customers["Age"] < 90) & (customers["Income"] < 600_000)
    ].copy()
    if len(customers) < 4:
        raise ValueError("At least four valid customers are required for clustering.")

    model_data = customers.drop(
        columns=[
            "Year_Birth",
            "Marital_Status",
            "ID",
            "Kidhome",
            "Teenhome",
            "Dt_Customer",
            *SPENDING_COLUMNS,
        ]
    )
    model_data = pd.get_dummies(
        model_data, columns=["Education", "Living_With"], dtype=float
    )
    return customers, model_data


st.title("🛒 SmartCart Customer Segmentation")
st.markdown(
    "Explore customer groups from purchasing behavior, household details, "
    "and engagement. The workflow cleans and engineers the data, scales the "
    "features, and clusters customers in a three-component PCA space."
)

with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload customer CSV", type="csv")
    algorithm = st.selectbox(
        "Clustering algorithm", ["Agglomerative", "K-Means"]
    )
    cluster_count = st.slider("Number of clusters", min_value=2, max_value=10, value=4)
    st.caption("Rows with age 90+ or income of $600,000+ are excluded.")

try:
    source = load_data(uploaded_file.getvalue() if uploaded_file else None)
    customers, model_data = prepare_features(source)
    if cluster_count >= len(customers):
        st.error("The number of clusters must be smaller than the number of customers.")
        st.stop()

    scaled_features = StandardScaler().fit_transform(model_data)
    pca = PCA(n_components=3)
    coordinates = pca.fit_transform(scaled_features)

    if algorithm == "K-Means":
        labels = KMeans(
            n_clusters=cluster_count, random_state=42, n_init=10
        ).fit_predict(coordinates)
    else:
        labels = AgglomerativeClustering(
            n_clusters=cluster_count, linkage="ward"
        ).fit_predict(coordinates)

    customers["Cluster"] = labels
    score = silhouette_score(
        coordinates,
        labels,
        sample_size=min(1000, len(customers)),
        random_state=42,
    )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Customers analyzed", f"{len(customers):,}")
    metric2.metric("Segments", cluster_count)
    metric3.metric("Silhouette score", f"{score:.3f}")
    metric4.metric(
        "PCA variance retained",
        f"{pca.explained_variance_ratio_.sum():.1%}",
    )

    overview_tab, profile_tab, data_tab = st.tabs(
        ["Segment overview", "Segment profiles", "Customer data"]
    )

    with overview_tab:
        left, right = st.columns(2)
        with left:
            st.subheader("Customers per segment")
            counts = customers["Cluster"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(counts.index.astype(str), counts.values, color="#3B82F6")
            ax.set_xlabel("Cluster")
            ax.set_ylabel("Customers")
            ax.grid(axis="y", alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader("Income and spending")
            fig, ax = plt.subplots(figsize=(7, 4))
            points = ax.scatter(
                customers["Total_Spending"],
                customers["Income"],
                c=labels,
                cmap="viridis",
                alpha=0.7,
                s=24,
            )
            ax.set_xlabel("Total spending")
            ax.set_ylabel("Income")
            fig.colorbar(points, ax=ax, label="Cluster")
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("PCA cluster map")
        fig, ax = plt.subplots(figsize=(10, 5))
        points = ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=labels,
            cmap="viridis",
            alpha=0.7,
            s=24,
        )
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        fig.colorbar(points, ax=ax, label="Cluster")
        ax.grid(alpha=0.2)
        st.pyplot(fig)
        plt.close(fig)

    with profile_tab:
        st.subheader("Average customer characteristics")
        summary_columns = [
            "Age",
            "Income",
            "Total_Spending",
            "Total_Children",
            "Recency",
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
            "NumWebVisitsMonth",
        ]
        summary = customers.groupby("Cluster")[summary_columns].mean().round(1)
        st.dataframe(summary, width="stretch")
        st.caption("Values are means for each segment; spending is in dataset currency units.")

    with data_tab:
        st.subheader("Clustered customer records")
        st.dataframe(customers, width="stretch", height=500)
        st.download_button(
            "Download clustered data",
            customers.to_csv(index=False).encode("utf-8"),
            file_name="smartcart_customer_segments.csv",
            mime="text/csv",
        )

except (ValueError, KeyError, TypeError) as error:
    st.error(str(error))
except FileNotFoundError:
    st.error("The default data.csv file was not found. Upload a customer CSV to continue.")

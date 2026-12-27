# streamlit_tax_risk_profiling_educational

"""
Streamlit Application (Educational Version):
Corporate Taxpayer Risk Profiling with K-Means Clustering

This educational version provides detailed, step-by-step explanations of each stage:
  1. Feature Engineering (computing EffectiveTaxRate)
  2. Preprocessing & Feature Scaling
  3. K-Means Clustering
  4. Mapping Clusters to Risk Categories
  5. Visualizing the Results (PCA, Bar Charts, Pairwise Scatter)
  6. Downloading Clustered Results

Dependencies (install via pip):
    pip install streamlit pandas numpy scikit-learn plotly

To run:
    1. Save this script as streamlit_tax_risk_profiling_educational.py
    2. In your terminal/command prompt:
         streamlit run streamlit_tax_risk_profiling_educational.py
    3. A browser window (or tab) will open with the app interface.
"""

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import plotly.express as px

# ---- Streamlit App Configuration ----

st.set_page_config(
    page_title="🔍 Taxpayer Risk Profiling (Educational)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🔍 Building ML Models for Public Service Optimization: Taxpayers Risk Profiling with K-Means Clustering")
st.markdown(
    """
    Welcome! This showcases the Practical Application of Machine Learning at the Federal Inland Revenue Service. This machine learning educational app walks you through how to:
    1. Compute *EffectiveTaxRate* from raw tax data.
    2. Preprocess and scale features so that K-Means can work effectively.
    3. Perform K-Means clustering to separate taxpayers into 3 distinct groups.
    4. Map each cluster to a risk category (Low, Medium, High)
    5. Visualize the clustering results with interactive plots.
    6. Download the final CSV with predicted risk labels.

    By the end of this session, you will understand how unsupervised learning (K-Means)
    can be applied to a real-world tax dataset for risk-profiling.
    """
)

# Sidebar instructions for educators/students
st.sidebar.header("📘 Instructions")
st.sidebar.markdown(
    """
    **Step-by-Step Guide**:

    1. **Prepare Your CSV** - Include columns exactly named:  
         `TaxpayerID`, `AnnualRevenue`, `TaxPaid`, `FilingDelays`, `AuditFindings`.  
       - Make sure there are NO typos or extra spaces in the headers.

    2. **Upload Data** - Click “Browse files” to upload your prepared CSV.

    3. **Feature Engineering** - We will compute `EffectiveTaxRate = TaxPaid / AnnualRevenue` for each taxpayer.

    4. **Preprocessing & Scaling** - K-Means is distance-based. To prevent any single feature (e.g., revenue) 
         from dominating, we scale all numeric features to have mean=0 and variance=1.

    5. **K-Means Clustering** - We choose **k = 3** clusters to represent:  
         - **Low Risk** (very compliant)  
         - **Medium Risk** (moderately compliant)  
         - **High Risk** (non-compliant)

    6. **Mapping Clusters to Risk Categories** - After clustering, compute the **average EffectiveTaxRate** in each cluster.  
       - Sort clusters from highest to lowest:  
         - Highest → **Low Risk** - Middle → **Medium Risk** - Lowest → **High Risk**

    7. **Visualizations** - **PCA Projection (2D)**: How clusters separate in reduced space.  
       - **Bar Chart**: Number of taxpayers in each risk group.  
       - **Pairwise Scatter**: Plot any two features to see clustering.

    8. **Download Results** - Click to download a CSV with `TaxpayerID`, the original columns,  
         plus `EffectiveTaxRate`, `ClusterLabel`, and `PredictedRisk`.

    9. **Learning Outcomes** - Understand why feature engineering is important.  
       - See how scaling affects unsupervised algorithms.  
       - Gain intuition for K-Means clustering.  
       - Learn how to map numeric cluster outputs to meaningful categories.



       Copyright @ Kola Okunola 2025
    """
)

# ---- File Upload and Validation ----

uploaded_file = st.file_uploader(
    label="1️⃣ Upload Corporate Taxpayer CSV",
    type=["csv"],
    help="CSV must include: TaxpayerID, AnnualRevenue, TaxPaid, FilingDelays, AuditFindings."
)

if uploaded_file is not None:
    ##### Step 1: Read and Validate the CSV #####
    df = pd.read_csv(uploaded_file)
    # Strip whitespace from column names to avoid misses
    df.columns = df.columns.str.strip()
    required_cols = ["TaxpayerID", "AnnualRevenue", "TaxPaid", "FilingDelays", "AuditFindings"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        st.error(f"❌ Missing columns in CSV: {missing_cols}")
        st.stop()
    st.success("✅ CSV successfully loaded! See a preview below:")
    st.dataframe(df.head(10))

    st.markdown("---")
    st.subheader("2️⃣ Feature Engineering: Compute EffectiveTaxRate")
    st.markdown(
        """
        **Why compute EffectiveTaxRate?** - Raw `TaxPaid` or `AnnualRevenue` alone doesn’t capture compliance efficiency.  
        - `EffectiveTaxRate = TaxPaid / AnnualRevenue` normalizes tax remittance by revenue size.  
        - Using EffectiveTaxRate addresses the issue of compliance efficiency.
        """
    )

    # Copy original DataFrame to avoid modifying it directly
    data = df.copy()

    # Avoid division by zero: if AnnualRevenue = 0, replace with a tiny number
    data["AnnualRevenue"] = data["AnnualRevenue"].replace(0, 1e-6)
    data["EffectiveTaxRate"] = data["TaxPaid"] / data["AnnualRevenue"]

    st.write("✅ `EffectiveTaxRate` column added.")
    st.markdown("#### Preview with EffectiveTaxRate")
    st.dataframe(data[["TaxpayerID", "AnnualRevenue", "TaxPaid", "EffectiveTaxRate"]].head(10))

    st.markdown("---")
    st.subheader("3️⃣ Preprocessing & Feature Scaling")
    st.markdown(
        """
        **Why scale features?** - K-Means clustering uses Euclidean distance.  
        - If one feature (e.g., AnnualRevenue) is much larger numerically than others,  
          it will dominate the distance calculation.  
        - Scaling (Standardization) transforms each feature to have:  
          - Mean = 0  
          - Standard Deviation = 1  
        - This ensures each feature contributes equally to cluster formation.
        """
    )

    # Select numeric features for clustering
    feature_cols = [
        "AnnualRevenue",
        "TaxPaid",
        "FilingDelays",
        "AuditFindings",
        "EffectiveTaxRate",
    ]
    X = data[feature_cols].values

    # Initialize StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # Fit to data then transform

    st.write("✅ Features scaled successfully.")
    st.markdown("#### Scaled Feature Snapshot (first 5 rows)")
    scaled_df = pd.DataFrame(X_scaled, columns=feature_cols).head(5)
    st.dataframe(scaled_df)

    st.markdown("---")
    st.subheader("4️⃣ K-Means Clustering (k = 3)")
    st.markdown(
        """
        **K-Means Algorithm Overview**:
        1. Choose `k` initial cluster centers (centroids) randomly.  
        2. Assign each data point to the nearest centroid (based on Euclidean distance).  
        3. Recompute each centroid as the mean of all points assigned to it.  
        4. Repeat steps 2 and 3 until centroids stabilize (convergence) or max iterations reached.

        In this app, we set `k = 3` ↦ we want 3 clusters, which we will later map to:
        - Cluster with highest average EffectiveTaxRate → Low Risk
        - Cluster with middle average EffectiveTaxRate → Medium Risk
        - Cluster with lowest average EffectiveTaxRate → High Risk
        """
    )

    # Perform KMeans clustering on scaled data
    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)
    data["ClusterLabel"] = cluster_labels  # Append cluster assignment to DataFrame

    st.write("✅ K-Means clustering completed.")
    st.write("**Cluster centers (in scaled feature space):**")
    st.write(pd.DataFrame(
        kmeans.cluster_centers_,
        columns=feature_cols,
        index=[f"Cluster {i}" for i in range(3)]
    ))

    st.markdown("---")
    st.subheader("5️⃣ Mapping Clusters to Risk Categories")
    st.markdown(
        """
        Now we interpret each cluster by computing the average EffectiveTaxRate of its members:
        1. For each cluster `i`, compute `avg_effective_rate_i`.
        2. Sort clusters by descending `avg_effective_rate`.
           - The cluster with the highest average tax rate is most compliant → **Low Risk**.
           - The cluster with the middle average tax rate → **Medium Risk**.
           - The cluster with the lowest average tax rate is least compliant → **High Risk**.
        3. Create a `RiskCategory` label for each taxpayer based on which cluster they belong to.
        """
    )

    # Compute average EffectiveTaxRate per cluster
    cluster_taxrate = (
        data.groupby("ClusterLabel")["EffectiveTaxRate"]
        .mean()
        .reset_index()
        .sort_values(by="EffectiveTaxRate", ascending=False)
        .reset_index(drop=True)
    )

    # Map clusters → Risk labels
    risk_map = {}
    risk_map[cluster_taxrate.loc[0, "ClusterLabel"]] = "Low"
    risk_map[cluster_taxrate.loc[1, "ClusterLabel"]] = "Medium"
    risk_map[cluster_taxrate.loc[2, "ClusterLabel"]] = "High"

    # Add PredictedRisk column to DataFrame
    data["PredictedRisk"] = data["ClusterLabel"].map(risk_map)

    st.write("✅ Risk categories assigned based on average EffectiveTaxRate.")
    st.markdown("#### Cluster Averages & Mapped Risk")
    st.table(
        cluster_taxrate.assign(
            MappedRisk=lambda dfc: dfc["ClusterLabel"].map(risk_map)
        ).rename(
            columns={
                "ClusterLabel": "Cluster ID",
                "EffectiveTaxRate": "Avg EffectiveTaxRate"
            }
        )
    )

    st.markdown("---")
    st.subheader("6️⃣ Examining Cluster Assignments")
    st.markdown(
        """
        Here’s a preview of the first 10 taxpayers, showing:
        - Original columns
        - Computed `EffectiveTaxRate`
        - `ClusterLabel` (0, 1, or 2)
        - `PredictedRisk` (Low / Medium / High)
        """
    )

    display_cols = required_cols + ["EffectiveTaxRate", "ClusterLabel", "PredictedRisk"]
    st.dataframe(data[display_cols].head(10))

    st.markdown("---")
    st.subheader("7️⃣ Interactive Visualizations")

    # 7.1 PCA Projection Explanation
    st.markdown(
        """
        **7.1 PCA Projection (2D): Visualizing High-Dimensional Clusters**

        **The Challenge: How do we visualize 5 features at once?**

        Our dataset has 5 features used for clustering (`AnnualRevenue`, `TaxPaid`, `FilingDelays`, `AuditFindings`, `EffectiveTaxRate`). We cannot create a simple 2D or 3D scatter plot to see all these features simultaneously. This is a common problem in machine learning known as the "curse of dimensionality."

        **The Solution: Principal Component Analysis (PCA)**

        PCA is a powerful **dimensionality reduction** technique. Its goal is to transform a large set of variables into a smaller one that still contains most of the information (i.e., the variance) from the original set.

        **How PCA Works (In Simple Terms):**

        1.  **Finding New Axes of Variation**: Imagine our data as a cloud of points in a 5-dimensional space. PCA finds the direction through this cloud where the points are most spread out. This direction becomes our first **Principal Component (PC1)**. It is the single axis that captures the most variance in the data.

        2.  **Finding the Next Best Axis**: Next, PCA finds a second direction that is perpendicular (orthogonal) to PC1 and captures the next highest amount of variance. This is the second **Principal Component (PC2)**.

        3.  **Projecting the Data**: PCA then projects each data point (each taxpayer) onto these new axes (PC1 and PC2). The result is a new, 2-dimensional representation of our original 5-dimensional data, making it possible to plot on a standard scatter chart.

        **What this plot shows:**

        * Each point represents a single taxpayer.
        * The `x-axis` (`Principal Component 1`) and `y-axis` (`Principal Component 2`) are the new, synthetic features created by PCA. They don't have a direct, simple name like "AnnualRevenue," but they represent the directions of maximum variance.
        * By coloring the points by their `PredictedRisk`, we can visually check if the clusters we found with K-Means are well-separated. If the colors group together nicely, it's a strong indication that our clustering was meaningful.
        """
    )

    # 7.1 PCA Projection Calculation and Plotting
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "PredictedRisk": data["PredictedRisk"]
    })

    fig_pca = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="PredictedRisk",
        title="PCA: Two-Dimensional Projection of Taxpayers",
        labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2"},
        template="plotly_white",
        width=700,
        height=500,
        color_discrete_map={  # Optional: for consistent coloring
            "Low": "green",
            "Medium": "orange",
            "High": "red"
        }
    )
    st.plotly_chart(fig_pca)

    st.markdown("<br>", unsafe_allow_html=True)  # Add some space

    # 7.2 Bar Chart
    st.markdown(
        """
        **7.2 Bar Chart: Risk Category Distribution** Shows how many taxpayers fall into the Low, Medium, and High Risk groups.
        """
    )
    risk_counts = data["PredictedRisk"].value_counts().reset_index()
    risk_counts.columns = ["PredictedRisk", "Count"]

    fig_bar = px.bar(
        risk_counts,
        x="PredictedRisk",
        y="Count",
        color="PredictedRisk",
        title="Count of Taxpayers by Predicted Risk Category",
        text="Count",
        labels={"Count": "Number of Taxpayers", "PredictedRisk": "Risk Category"},
        template="plotly_white",
        width=700,
        height=400,
        color_discrete_map={
            "Low": "green",
            "Medium": "orange",
            "High": "red"
        }
    )
    fig_bar.update_traces(textposition="outside")
    st.plotly_chart(fig_bar)

    st.markdown("<br>", unsafe_allow_html=True)  # Add some space

    # 7.3 Pairwise Scatter
    st.markdown(
        """
        **7.3 Pairwise Feature Scatter** Pick any two features (e.g., `AnnualRevenue` vs. `EffectiveTaxRate`) and color by `PredictedRisk` to explore how clusters form and interact with the original features.
        """
    )
    st.markdown("**Select Two Features for Pairwise Scatter**")
    x_axis = st.selectbox("X-axis Feature", feature_cols, index=0)
    y_axis = st.selectbox("Y-axis Feature", feature_cols, index=4)  # default EffectiveTaxRate

    fig_scatter = px.scatter(
        data,
        x=x_axis,
        y=y_axis,
        color="PredictedRisk",
        title=f"{y_axis} vs {x_axis} Colored by Predicted Risk",
        labels={x_axis: x_axis, y_axis: y_axis},
        template="plotly_white",
        width=700,
        height=500,
        color_discrete_map={
            "Low": "green",
            "Medium": "orange",
            "High": "red"
        }
    )
    st.plotly_chart(fig_scatter)

    st.markdown("---")
    st.subheader("8️⃣ Download Clustered Results")
    st.markdown(
        """
        You can download a CSV that includes:
        - Original columns (`TaxpayerID`, `AnnualRevenue`, `TaxPaid`, `FilingDelays`, `AuditFindings`)
        - Computed `EffectiveTaxRate`
        - `ClusterLabel` (0,1,2)
        - `PredictedRisk` (Low, Medium, High)
        """
    )

    output_df = data[display_cols]


    # Use a function to convert dataframe to csv to avoid issues with Streamlit's caching
    @st.cache_data
    def convert_df_to_csv(df):
        return df.to_csv(index=False).encode('utf-8')


    csv_buffer = convert_df_to_csv(output_df)

    st.download_button(
        label="💾 Download CSV with Predicted Risk Labels",
        data=csv_buffer,
        file_name="taxpayer_risk_profiles_educational.csv",
        mime="text/csv"
    )

    st.success("🎉 Analysis complete! You now have a fully annotated dataset for further study.")

else:
    # If no file uploaded yet, show placeholder text
    st.info("Awaiting CSV upload to begin the educational walkthrough...")
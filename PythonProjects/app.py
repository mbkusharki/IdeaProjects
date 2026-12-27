# Save this code as 'app.py'
#
# --- DEPENDENCIES ---
# pip install streamlit pandas scikit-learn plotly
# --------------------

import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import warnings

# --- Page and Error Handling Configuration ---
warnings.filterwarnings('ignore')
st.set_page_config(
    layout="wide",
    page_title="Customer Analytics Dashboard",
    page_icon="📊"
)

# --- Custom Styling (CSS) ---
st.markdown("""
<style>
    .main { background-color: #f5f5f5; }
    .st-emotion-cache-16txtl3 { padding-top: 2rem; }
    h1, h2, h3 { color: #0c3c78; font-family: 'Helvetica Neue', sans-serif; font-weight: 600; }
    .stMarkdown p { font-size: 17px; line-height: 1.6; }
    .stButton>button {
        color: #ffffff; background-color: #0068c9; border: 2px solid #0068c9;
        border-radius: 8px; padding: 10px 20px; font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover { background-color: #ffffff; color: #0068c9; }
    .st-expander { border: 1px solid #e0e0e0; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(uploaded_file):
    """Loads data from an uploaded CSV file."""
    try:
        data = pd.read_csv(uploaded_file)
        return data
    except Exception as e:
        st.error(f"Error reading the uploaded CSV file: {e}")
        return None


def customer_segmentation(df):
    """Performs and displays the customer segmentation analysis with detailed explanations."""
    st.header("🛍️ Customer Segmentation Analysis")
    # --- NEW: Added detailed explanations ---
    st.markdown("""
    **Customer Segmentation** is the process of dividing a customer base into groups of individuals that have similar characteristics. It is a cornerstone of modern marketing, allowing businesses to create targeted and effective campaigns instead of using a one-size-fits-all approach.

    For this task, we will use **K-Means Clustering**, a powerful and popular **unsupervised learning** algorithm.

    #### What is K-Means Clustering?
    K-Means is an algorithm that finds a specified number of groups (K) in a dataset. "Unsupervised" means that we don't provide the algorithm with any predefined labels or outcomes; instead, it discovers the natural groupings in the data on its own.

    **How it works (in simple steps):**
    1.  **Choose K:** We first decide how many clusters (K) we want to find.
    2.  **Initialize Centroids:** The algorithm randomly places K points, called centroids, among the data.
    3.  **Assign Data Points:** Each customer (data point) is assigned to the nearest centroid. This forms the initial K clusters.
    4.  **Update Centroids:** The center of each cluster is recalculated by finding the average position of all points within it. This new center becomes the new centroid for that cluster.
    5.  **Repeat:** Steps 3 and 4 are repeated until the centroids no longer move significantly. At this point, the clusters are stable, and the algorithm has converged.
    """)

    st.info("This analysis requires columns named 'Age', 'AnnualIncome_k', and 'TotalSpending'.")
    features_for_clustering = ['Age', 'AnnualIncome_k', 'TotalSpending']

    if not all(feature in df.columns for feature in features_for_clustering):
        st.error(f"One or more required columns ({features_for_clustering}) not found. Cannot perform segmentation.")
        return

    X = df[features_for_clustering]

    with st.expander("Step 1: Explore and Select Features", expanded=True):
        st.markdown("Let's visualize the distribution of each selected feature from your data.")
        col1, col2, col3 = st.columns(3)
        with col1:
            fig = px.histogram(X, x='Age', nbins=20, title='Age Distribution', color_discrete_sequence=['#0068c9'])
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(X, x='AnnualIncome_k', nbins=20, title='Annual Income Distribution',
                               color_discrete_sequence=['#008080'])
            st.plotly_chart(fig, use_container_width=True)
        with col3:
            fig = px.histogram(X, x='TotalSpending', nbins=20, title='Total Spending Distribution',
                               color_discrete_sequence=['#ff6347'])
            st.plotly_chart(fig, use_container_width=True)

    with st.expander("Step 2: Scale the Data for Fair Comparison", expanded=True):
        st.markdown(
            "The K-Means algorithm uses distances to assign points to clusters. To prevent features with larger ranges (like income) from dominating this calculation, we **standardize** our data.")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        st.markdown("**Data Before and After Scaling:**")
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Original Data")
            st.dataframe(X.head())
        with col2:
            st.caption("Standardized Data")
            st.dataframe(pd.DataFrame(X_scaled, columns=X.columns).head())

    with st.expander("Step 3: Find the Optimal Number of Clusters (K)", expanded=True):
        st.markdown(
            "This is a crucial part of the K-Means process. The **Elbow Method** helps us find a data-driven value for K by identifying the point of diminishing returns.")
        wcss = []
        k_range = range(1, 11)
        with st.spinner('Calculating WCSS for various K...'):
            for i in k_range:
                kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init='auto')
                kmeans.fit(X_scaled)
                wcss.append(kmeans.inertia_)

        fig_elbow = go.Figure(
            data=go.Scatter(x=list(k_range), y=wcss, mode='lines+markers', marker=dict(color='#0068c9')))
        fig_elbow.update_layout(title_text='The Elbow Method for Optimal K', xaxis_title='Number of Clusters (K)',
                                yaxis_title='WCSS')
        st.plotly_chart(fig_elbow, use_container_width=True)

    with st.expander("Step 4: Visualize and Profile the Segments", expanded=True):
        k_optimal = st.slider("Select Number of Clusters (K)", 2, 10, 4,
                              help="Choose the number of segments based on the Elbow Method plot above.")
        st.markdown(
            f"Now, we run the K-Means algorithm with our chosen **K={k_optimal}** to get the final customer segments.")
        kmeans = KMeans(n_clusters=k_optimal, init='k-means++', random_state=42, n_init='auto')
        df['Cluster'] = kmeans.fit_predict(X_scaled)

        st.subheader("Interactive Segment Visualizations")
        symbol_plotting = 'Gender' if 'Gender' in df.columns else None
        fig_3d = px.scatter_3d(df, x='Age', y='AnnualIncome_k', z='TotalSpending',
                               color='Cluster', symbol=symbol_plotting,
                               title=f'{k_optimal} Customer Segments in 3D',
                               labels={'Cluster': 'Segment', 'AnnualIncome_k': 'Annual Income (k$)',
                                       'TotalSpending': 'Total Spending ($)'})
        st.plotly_chart(fig_3d, use_container_width=True)

        st.subheader("Profiling the Segments")
        segment_analysis = df.groupby('Cluster')[features_for_clustering].mean().reset_index()
        fig_bar = px.bar(segment_analysis, x='Cluster', y=features_for_clustering, barmode='group',
                         title='Average Characteristics per Segment')
        st.plotly_chart(fig_bar, use_container_width=True)


def predictive_analytics(df):
    """Performs and displays the predictive analytics model."""
    st.header("🔮 Predictive Analytics")
    st.markdown("""
    **Predictive Analytics** uses historical data, statistical algorithms, and machine learning techniques to predict future outcomes. Instead of just describing the past, it helps us forecast what might happen, allowing for proactive and data-driven decisions.

    In this section, we'll build a **Regression Model**.

    #### What is Regression?
    Regression is a type of supervised machine learning used to predict a **continuous numerical value**. Unlike classification, which predicts a category (e.g., 'Yes'/'No', 'Cat'/'Dog'), regression predicts a quantity.
    """)

    st.info("Please select the features (inputs) and the target (output) you wish to predict.")

    all_columns = df.columns.tolist()
    default_target = next((col for col in ['ChurnScore', 'LTV', 'TotalSpending'] if col in all_columns),
                          all_columns[-1])
    target_index = all_columns.index(default_target)

    target = st.selectbox("Select Target Variable (what to predict)", all_columns, index=target_index)
    potential_features = [col for col in all_columns if col != target and 'ID' not in col]
    features = st.multiselect("Select Feature Variables (inputs)", potential_features, default=potential_features)

    if not features or not target:
        st.warning("Please select at least one feature and a target variable.")
        return

    X = df[features]
    y = df[target]
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)])

    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        st.success("Your target variable is numerical, so we will build a **Regression Model** to predict its value.")
    else:
        st.error(
            "This demo currently supports Regression tasks only (predicting numbers). Please select a numerical target with more than 10 unique values.")
        return

    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_pipeline.fit(X_train, y_train)

    with st.expander("Step 1: Model Performance", expanded=True):
        st.markdown("We test our model on unseen data to see how well it performs.")
        y_pred = model_pipeline.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        st.metric(label="Root Mean Squared Error (RMSE)", value=f"{rmse:.2f}")
        st.markdown("*(Lower RMSE is better. It represents the model's typical prediction error.)*")

        fig_preds = go.Figure()
        fig_preds.add_trace(go.Scatter(x=y_test, y=y_pred, mode='markers', name='Predictions',
                                       marker=dict(color='rgba(0, 104, 201, 0.6)')))
        fig_preds.add_trace(
            go.Scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()], mode='lines', name='Ideal Line',
                       line=dict(color='red', dash='dash')))
        fig_preds.update_layout(title=f'Actual vs. Predicted {target}', xaxis_title=f'Actual {target}',
                                yaxis_title=f'Predicted {target}')
        st.plotly_chart(fig_preds, use_container_width=True)

    with st.expander("Step 2: Try the Predictor Yourself!", expanded=True):
        st.markdown("Use the controls below to describe a customer and get a real-time prediction.")

        user_inputs = {}
        cols = st.columns(3)
        for i, feature in enumerate(features):
            with cols[i % 3]:
                if feature in numerical_features:
                    min_val = float(df[feature].min())
                    max_val = float(df[feature].max())
                    mean_val = float(df[feature].mean())
                    user_inputs[feature] = st.slider(f"Select {feature}", min_val, max_val, value=mean_val,
                                                     key=f"pred_{feature}")
                elif feature in categorical_features:
                    options = df[feature].unique().tolist()
                    user_inputs[feature] = st.selectbox(f"Select {feature}", options, key=f"pred_{feature}")

        if st.button("✨ Predict"):
            pred_df = pd.DataFrame([user_inputs])
            pred_df = pred_df[features]

            prediction = model_pipeline.predict(pred_df)
            st.success(f"### Predicted {target}: **{prediction[0]:.2f}**")

            if target == 'ChurnScore':
                st.markdown("---")
                st.markdown("#### What does this score mean?")
                st.markdown("""
                The Churn Score represents the likelihood of a customer to churn (i.e., stop being a customer). It's a key indicator for proactive customer retention.

                - **High Score (e.g., > 0.70):** 🚨 This customer is at a **high risk** of leaving.
                - **Medium Score (e.g., 0.40-0.70):** ⚠️ This customer is **on the fence**.
                - **Low Score (e.g., < 0.40):** ✅ This customer is likely **loyal and satisfied**.
                """)


def main():
    """Main function to orchestrate the Streamlit application."""
    st.title(
        "ML Models for Business Analytics (Customer Segmentation & Predictive Analytics) Machine Learning Educational App1 🚀")

    st.sidebar.title("Setup")
    uploaded_file = st.sidebar.file_uploader("Upload your Customer CSV File", type=["csv"])

    if uploaded_file is not None:
        df = load_data(uploaded_file)
        if df is not None:
            st.sidebar.success("File Uploaded Successfully!")
            st.sidebar.markdown("---")
            st.sidebar.title("🧭 Navigation")
            page = st.sidebar.radio("Choose an Analysis:",
                                    ["🏠 Home", "🛍️ Customer Segmentation", "🔮 Predictive Analytics"],
                                    label_visibility="collapsed")

            if page == "🏠 Home":
                st.markdown(
                    "### A tool to explore customer segmentation and predictive analytics using machine learning. Welcome to Your Interactive Machine Learning Lab!")
                st.markdown("Your data has been loaded. Use the navigation to select an analysis. Below is a preview.")
                st.subheader("Data Preview")
                st.dataframe(df.head(10), use_container_width=True)
            elif page == "🛍️ Customer Segmentation":
                customer_segmentation(df)
            elif page == "🔮 Predictive Analytics":
                predictive_analytics(df)
    else:
        st.info("👋 Welcome! Please upload a CSV file using the sidebar to begin your analysis.")
        st.markdown("""
        This application allows you to perform two types of analysis on your own customer data:
        - **Customer Segmentation:** Automatically discover distinct groups in your customer base.
        - **Predictive Analytics:** Build a model to predict customer behavior.

        **To start, drag and drop a CSV file into the uploader on the left.**


        **Copyright @ Kola Okunola 2025**
        """)


if __name__ == "__main__":
    main()
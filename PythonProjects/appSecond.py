"""
Streamlit Application for Customer Segmentation and Predictive Analytics
Author: [Your Name]
date: [today's date]

dependencies:
    pip install streamlit pandas numpy scikit-learn matplotlib

how to run:
    1. save this file as `app.py`.
    2. in your terminal, navigate to the folder containing `app.py`.
    3. run: streamlit run app.py
    4. a browser window will open with the app interface.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------------------------------
# STEP-BY-STEP GUIDE (Educational Commentary)
#
# This Streamlit app is divided into two major sections:
#  1) Customer Segmentation (using K-Means Clustering)
#  2) Predictive Analytics (predicting ChurnScore via a regression model)
#
# Within each section, we will:
#   • Load and preview the uploaded CSV data
#   • Preprocess features (encode categorical variables, scale numeric features)
#   • Build and train the appropriate model (K-Means for clustering, RandomForest for regression)
#   • Visualize outcomes with clear, annotated plots
#   • Provide explanations at each step to aid student understanding
# ----------------------------------------------------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Customer Segmentation & Predictive Analytics", layout="wide")
    st.title("📊 Customer Segmentation & Predictive Analytics Educational App2")

    # ------------------------------------------------------------
    # SECTION 1: Data Upload and Preview
    # ------------------------------------------------------------
    st.header("1. Load & Preview Customer Data")
    st.markdown("""
    **Step 1:** Upload your customer CSV file using the uploader below.  
    The CSV should contain at least the following columns (case-sensitive):
    ```
    CustomerID, Age, Gender, Location, AnnualIncome_k,
    PurchaseFrequency_Monthly, AvgTransactionValue, TotalSpending,
    DaysSinceLastPurchase, WebsiteVisits_Monthly, LTV, ChurnScore
    ```
    """)
    uploaded_file = st.file_uploader("Upload Customer CSV File", type=["csv"])

    if uploaded_file is not None:
        # 1.1 Read CSV into DataFrame
        df = pd.read_csv(uploaded_file)
        st.success("✅ File successfully loaded!")
        st.subheader("Preview of Uploaded Data")
        st.dataframe(df.head(10))

        # 1.2 Basic Data Summary
        st.markdown("**Data Summary (Descriptive Statistics):**")
        st.dataframe(df.describe(include='all').transpose())

        # Show number of missing values (for educational discussion)
        missing = df.isnull().sum()
        st.markdown("**Missing Values in Each Column:**")
        st.dataframe(missing.to_frame(name="MissingCount"))

        # ------------------------------------------------------------
        # SECTION 2: Customer Segmentation with K-Means
        # ------------------------------------------------------------
        st.header("2. Customer Segmentation (K-Means Clustering)")
        st.markdown("""
        **Overview:**  
        We will use the K-Means algorithm to group customers into segments based on their behavior and demographics.
        In this example, we will:
          1. Encode categorical features (`Gender`, `Location`) as numeric codes.
          2. Select relevant numeric features for clustering.
          3. Scale features for equal weighting.
          4. Apply K-Means with _k=3_ clusters (Low, Medium, High).
          5. Visualize the clusters.
        """)

        # 2.1 Encode Categorical Variables
        st.markdown("**Step 2:** Encode categorical variables (`Gender`, `Location`).")
        df_seg = df.copy()  # Work on a copy for segmentation
        le_gender = LabelEncoder()
        le_location = LabelEncoder()

        # Fit LabelEncoders on non-null values
        df_seg['Gender_enc'] = le_gender.fit_transform(df_seg['Gender'].astype(str))
        df_seg['Location_enc'] = le_location.fit_transform(df_seg['Location'].astype(str))

        st.write("Encoded `Gender` classes:", list(le_gender.classes_))
        st.write("Encoded `Location` classes:", list(le_location.classes_))

        # 2.2 Select Numeric Features for Clustering
        st.markdown("**Step 3:** Select numeric features for clustering.")
        # Commonly used features: AnnualIncome_k, PurchaseFrequency_Monthly, AvgTransactionValue, TotalSpending,
        # DaysSinceLastPurchase, WebsiteVisits_Monthly, LTV, plus encoded categorical columns.
        features = [
            'Age',
            'AnnualIncome_k',
            'PurchaseFrequency_Monthly',
            'AvgTransactionValue',
            'TotalSpending',
            'DaysSinceLastPurchase',
            'WebsiteVisits_Monthly',
            'LTV',
            'Gender_enc',
            'Location_enc'
        ]
        st.write("Features used:", features)

        X = df_seg[features].values

        # 2.3 Scale Features
        st.markdown("**Step 4:** Scale features using `StandardScaler` for equal weighting.")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 2.4 Determine Number of Clusters (Elbow Method - optional demonstration)
        st.markdown("**Step 5 (Optional):** Compute sum of squared distances for different k to visualize Elbow Method.")
        # For educational purposes, show elbow chart for k=1 to 6
        inertia = []
        K = range(1, 7)
        for k in K:
            km = KMeans(n_clusters=k, random_state=42)
            km.fit(X_scaled)
            inertia.append(km.inertia_)

        fig_elbow, ax_elbow = plt.subplots()
        ax_elbow.plot(K, inertia, 'bx-')
        ax_elbow.set_xlabel('k (Number of clusters)')
        ax_elbow.set_ylabel('Inertia (Sum of squared distances)')
        ax_elbow.set_title('Elbow Method for Optimal k')
        st.pyplot(fig_elbow)
        st.markdown("""
        From the Elbow chart above, you can choose the _k_ where the inertia curve bends ("elbow").  
        For simplicity in this tutorial, we will set **k = 3**.
        """)

        # 2.5 Apply K-Means with k=3
        st.markdown("**Step 6:** Fit K-Means with **k = 3**.")
        k = 3
        kmeans = KMeans(n_clusters=k, random_state=42)
        df_seg['Cluster'] = kmeans.fit_predict(X_scaled)

        # Add cluster labels to original DataFrame
        df_with_clusters = df_seg.copy()
        st.success(f"🔍 K-Means clustering completed with {k} clusters.")

        # 2.6 Cluster Size Overview
        st.markdown("**Cluster Sizes:**")
        cluster_counts = df_with_clusters['Cluster'].value_counts().sort_index()
        st.bar_chart(cluster_counts)

        # 2.7 Visualize Clusters (Two-Feature Scatter)
        st.markdown("""
        **Step 7:** Visualize clusters on a 2D scatter plot using `AnnualIncome_k` vs `TotalSpending`.
        Each point is colored by its cluster assignment.
        """)
        fig_scatter, ax_scatter = plt.subplots()
        scatter = ax_scatter.scatter(
            df_with_clusters['AnnualIncome_k'],
            df_with_clusters['TotalSpending'],
            c=df_with_clusters['Cluster'],
            cmap='viridis',
            alpha=0.6
        )
        ax_scatter.set_xlabel('Annual Income (k)')
        ax_scatter.set_ylabel('Total Spending')
        ax_scatter.set_title('Customer Segments: Income vs Spending')
        legend1 = ax_scatter.legend(*scatter.legend_elements(),
                                    title="Cluster")
        ax_scatter.add_artist(legend1)
        st.pyplot(fig_scatter)
        st.markdown("""
        **Interpretation:**  
        - Customers in **Cluster 0** (color-coded) might represent low spenders,  
        - **Cluster 1** might be average spenders,  
        - **Cluster 2** might be high spenders.  
        Use domain knowledge and further analysis to label clusters meaningfully (e.g., 'High Value', 'Medium Value', 'Low Value').
        """)

        # 2.8 Preview Clustered Data
        st.subheader("Clustered Data Preview")
        st.dataframe(df_with_clusters.head(10))

        # ------------------------------------------------------------
        # SECTION 3: Predictive Analytics (ChurnScore Regression)
        # ------------------------------------------------------------
        st.header("3. Predictive Analytics (Predicting Customer ChurnScore)")
        st.markdown("""
        **Overview:**  
        We will train a regression model to predict the `ChurnScore` (continuous between 0 and 1) for each customer.  
        Steps include:
          1. Selecting features (same as clustering, minus the `ChurnScore` and `CustomerID`).
          2. Splitting data into training and test sets.
          3. Training a RandomForestRegressor.
          4. Evaluating model performance.
          5. Displaying feature importances and allowing prediction on new data.
        """)

        # 3.1 Prepare Data for Regression
        st.markdown("**Step 1:** Prepare features (`X_reg`) and target (`y_reg`).")
        df_reg = df.copy()

        # Encode categorical variables for regression
        df_reg['Gender_enc'] = le_gender.fit_transform(df_reg['Gender'].astype(str))
        df_reg['Location_enc'] = le_location.fit_transform(df_reg['Location'].astype(str))

        # Features for regression (exclude CustomerID and ChurnScore)
        feature_cols = [
            'Age',
            'AnnualIncome_k',
            'PurchaseFrequency_Monthly',
            'AvgTransactionValue',
            'TotalSpending',
            'DaysSinceLastPurchase',
            'WebsiteVisits_Monthly',
            'LTV',
            'Gender_enc',
            'Location_enc'
        ]
        X_reg = df_reg[feature_cols].values
        y_reg = df_reg['ChurnScore'].values

        # 3.2 Split into Train and Test Sets
        st.markdown("**Step 2:** Split data into training (80%) and testing (20%) sets.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )

        # 3.3 Scale Features (Using StandardScaler fitted on training data)
        st.markdown("**Step 3:** Scale features using `StandardScaler` (fit on training data).")
        scaler_reg = StandardScaler()
        X_train_scaled = scaler_reg.fit_transform(X_train)
        X_test_scaled = scaler_reg.transform(X_test)

        # 3.4 Train Random Forest Regressor
        st.markdown("**Step 4:** Train a `RandomForestRegressor` on the training data.")
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train_scaled, y_train)

        # 3.5 Evaluate Model Performance
        st.markdown("**Step 5:** Evaluate model performance on the test set.")
        y_pred = rf.predict(X_test_scaled)
        rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
        mae = metrics.mean_absolute_error(y_test, y_pred)
        r2 = metrics.r2_score(y_test, y_pred)

        st.write(f"- Root Mean Squared Error (RMSE): **{rmse:.4f}**")
        st.write(f"- Mean Absolute Error (MAE): **{mae:.4f}**")
        st.write(f"- R² Score: **{r2:.4f}**")

        # 3.6 Plot Actual vs Predicted
        st.markdown("**Step 6:** Visualize Actual vs. Predicted `ChurnScore`.")
        fig_pred, ax_pred = plt.subplots()
        ax_pred.scatter(y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='w')
        ax_pred.plot([0, 1], [0, 1], 'r--')  # 45-degree reference line
        ax_pred.set_xlabel("Actual ChurnScore")
        ax_pred.set_ylabel("Predicted ChurnScore")
        ax_pred.set_title("Actual vs Predicted ChurnScore")
        st.pyplot(fig_pred)

        # 3.7 Feature Importances
        st.markdown("**Step 7:** Display feature importances from the Random Forest model.")
        importances = rf.feature_importances_
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        st.write("Top features influencing ChurnScore prediction:")
        st.dataframe(importance_df)

        fig_imp, ax_imp = plt.subplots()
        ax_imp.barh(importance_df['Feature'], importance_df['Importance'], color='teal', edgecolor='black')
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("Feature Importances")
        ax_imp.invert_yaxis()
        st.pyplot(fig_imp)

        # 3.8 Predict on New Customer Input (Interactive Section)
        st.subheader("🔮 Predict `ChurnScore` for a New Customer")
        st.markdown("""
        **Step 8:** Input new customer details below and click **Predict** to estimate their `ChurnScore`.
        """)

        # 3.8.1 Collect input via Streamlit widgets
        with st.form("prediction_form"):
            st.markdown("**Enter Customer Attributes:**")
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            gender_choice = st.selectbox("Gender", options=list(le_gender.classes_))
            location_choice = st.selectbox("Location", options=list(le_location.classes_))
            annual_income = st.number_input("Annual Income (k)", min_value=0.0, value=50.0)
            purchase_freq = st.number_input("Purchase Frequency (Monthly)", min_value=0.0, value=1.0)
            avg_transaction = st.number_input("Avg Transaction Value", min_value=0.0, value=50.0)
            total_spending = st.number_input("Total Spending", min_value=0.0, value=500.0)
            days_since_last = st.number_input("Days Since Last Purchase", min_value=0, value=30)
            website_visits = st.number_input("Website Visits (Monthly)", min_value=0, value=5)
            ltv = st.number_input("LTV (Customer Lifetime Value)", min_value=0.0, value=1000.0)

            predict_button = st.form_submit_button(label="Predict ChurnScore")

        if predict_button:
            # 3.8.2 Build DataFrame for new input
            new_data = pd.DataFrame({
                'Age': [age],
                'AnnualIncome_k': [annual_income],
                'PurchaseFrequency_Monthly': [purchase_freq],
                'AvgTransactionValue': [avg_transaction],
                'TotalSpending': [total_spending],
                'DaysSinceLastPurchase': [days_since_last],
                'WebsiteVisits_Monthly': [website_visits],
                'LTV': [ltv],
                'Gender_enc': [le_gender.transform([gender_choice])[0]],
                'Location_enc': [le_location.transform([location_choice])[0]]
            })

            # 3.8.3 Scale new input features
            new_data_scaled = scaler_reg.transform(new_data.values)

            # 3.8.4 Predict and display result
            predicted_churn = rf.predict(new_data_scaled)[0]
            st.markdown(f"### Predicted ChurnScore: **{predicted_churn:.4f}**")
            st.markdown("""
            **Interpretation:**  
            - ChurnScore ranges from 0 (very unlikely to churn) to 1 (very likely to churn).  
            - Use this score to identify high-risk customers for targeted retention campaigns.
            """)

    else:
        st.info("🔍 Please upload a customer CSV file to get started.")

    st.markdown("---")
    st.markdown("© 2025 Customer Analytics Educational App. All rights reserved.")

if __name__ == "__main__":
    main()

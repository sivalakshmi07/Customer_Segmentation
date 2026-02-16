import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="Customer Segmentation App", layout="wide")

st.title("🛍️ Customer Segmentation & Marketing Analysis")
st.write("Interactive Machine Learning Dashboard")

# ==============================
# File Upload
# ==============================

uploaded_file = st.file_uploader("Upload Customer Dataset (CSV)", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Raw Data Preview")
    st.dataframe(df.head())

    # ==============================
    # Select Features
    # ==============================

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    selected_features = st.multiselect(
        "Select Features for Clustering",
        numeric_cols,
        default=numeric_cols
    )

    if len(selected_features) > 1:

        X = df[selected_features]

        # ==============================
        # Scaling
        # ==============================

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        st.success("Data Scaled Successfully")

        # ==============================
        # PCA
        # ==============================

        st.subheader("🔍 PCA Analysis")

        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)

        explained_variance = np.cumsum(pca.explained_variance_ratio_)

        fig, ax = plt.subplots()
        ax.plot(range(1, len(explained_variance)+1), explained_variance, marker='o')
        ax.set_xlabel("Number of Components")
        ax.set_ylabel("Cumulative Explained Variance")
        ax.set_title("PCA Explained Variance")
        st.pyplot(fig)

        # 2D PCA Visualization
        pca_2 = PCA(n_components=2)
        X_pca_2 = pca_2.fit_transform(X_scaled)

        # ==============================
        # Elbow Method
        # ==============================

        st.subheader("📉 Elbow Method")

        inertia = []
        K_range = range(2, 11)

        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42)
            km.fit(X_scaled)
            inertia.append(km.inertia_)

        fig2, ax2 = plt.subplots()
        ax2.plot(K_range, inertia, marker='o')
        ax2.set_xlabel("Number of Clusters")
        ax2.set_ylabel("Inertia")
        ax2.set_title("Elbow Method")
        st.pyplot(fig2)

        # ==============================
        # Silhouette Scores
        # ==============================

        st.subheader("📊 Silhouette Score Analysis")

        sil_scores = []

        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42)
            labels = km.fit_predict(X_scaled)
            sil_scores.append(silhouette_score(X_scaled, labels))

        fig3, ax3 = plt.subplots()
        ax3.bar(K_range, sil_scores)
        ax3.set_xlabel("Number of Clusters (k)")
        ax3.set_ylabel("Silhouette Score")
        ax3.set_title("Silhouette Scores (Higher is Better)")
        st.pyplot(fig3)

        # ==============================
        # Choose k interactively
        # ==============================

        st.subheader("⚙️ Choose Number of Clusters")

        k_selected = st.slider("Select k", 2, 10, 2)

        kmeans = KMeans(n_clusters=k_selected, random_state=42)
        df["Cluster"] = kmeans.fit_predict(X_scaled)

        # ==============================
        # PCA Cluster Visualization
        # ==============================

        st.subheader("🎯 Cluster Visualization (2D PCA)")

        fig4, ax4 = plt.subplots(figsize=(8,6))
        scatter = ax4.scatter(X_pca_2[:,0], X_pca_2[:,1], c=df["Cluster"], cmap='viridis', alpha=0.7)
        ax4.set_xlabel("PC1")
        ax4.set_ylabel("PC2")
        ax4.set_title(f"KMeans Clustering (k={k_selected})")
        st.pyplot(fig4)

        # ==============================
        # Final Segment Summary
        # ==============================

        st.subheader("📋 Final Customer Segments Summary")

        summary = df.groupby("Cluster")[selected_features].mean()
        summary["Count"] = df["Cluster"].value_counts()
        st.dataframe(summary)

        # ==============================
        # Marketing Recommendations
        # ==============================

        st.subheader("📢 Marketing Recommendations")

        for cluster in summary.index:
            avg_income = summary.loc[cluster, selected_features[1]] if len(selected_features) > 1 else 0
            avg_spend = summary.loc[cluster, selected_features[2]] if len(selected_features) > 2 else 0

            st.markdown(f"### Cluster {cluster}")

            if avg_income > df[selected_features[1]].mean() and avg_spend > df[selected_features[2]].mean():
                st.write("💎 High Income, High Spend → Target with Premium Ads")
            elif avg_income > df[selected_features[1]].mean():
                st.write("🏦 High Income, Low Spend → Offer Investment Plans")
            elif avg_spend > df[selected_features[2]].mean():
                st.write("🛍️ Low Income, High Spend → Offer Discounts")
            else:
                st.write("💰 Low Income, Low Spend → Budget Segment")

        # ==============================
        # Hierarchical Clustering
        # ==============================

        st.subheader("🌳 Hierarchical Clustering (Optional Sample Mode)")

        sample_size = st.slider("Sample Size for Dendrogram (Large data is slow)", 100, 2000, 500)

        if st.button("Generate Dendrogram"):

            sample_data = X_scaled[:sample_size]

            linked = linkage(sample_data, method='ward')

            fig5 = plt.figure(figsize=(10,5))
            dendrogram(linked)
            plt.title("Dendrogram")
            st.pyplot(fig5)

        # ==============================
        # Hierarchical Clustering Scatter
        # ==============================

        if st.button("Run Hierarchical Clustering (2 Clusters)"):

            hc = AgglomerativeClustering(n_clusters=2)
            df["HC_Cluster"] = hc.fit_predict(X_scaled)

            fig6, ax6 = plt.subplots(figsize=(8,6))
            ax6.scatter(X[selected_features[1]], X[selected_features[2]],
                        c=df["HC_Cluster"], cmap='plasma', alpha=0.7)
            ax6.set_xlabel(selected_features[1])
            ax6.set_ylabel(selected_features[2])
            ax6.set_title("Hierarchical Clustering Result")
            st.pyplot(fig6)

else:
    st.info("Please upload a CSV file to start.")

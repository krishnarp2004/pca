import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import streamlit as st
import matplotlib.pyplot as plt

# --- Streamlit UI ---
st.title("⚽ FIFA 2026 Player Performance PCA")

# File uploader
uploaded_file = st.file_uploader("Upload FIFA dataset (CSV)", type="csv")

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", df.head())

    # Preprocess: numeric features only
    numeric_df = df.select_dtypes(include=[np.number])
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)

    # PCA with 2 components
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled_data)

    # Save PCA model
    with open("pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)

    # Create PCA DataFrame
    pca_df = pd.DataFrame(pca_data, columns=["PC1", "PC2"])
    st.write("PCA Result:", pca_df.head())

    # Scatterplot
    fig, ax = plt.subplots()
    ax.scatter(pca_df["PC1"], pca_df["PC2"], alpha=0.6)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("PCA of FIFA Player Performance")
    st.pyplot(fig)

    # Show explained variance
    st.write("Explained Variance Ratio:", pca.explained_variance_ratio_)

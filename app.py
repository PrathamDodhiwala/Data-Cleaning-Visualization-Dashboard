import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Data Cleaning & Visualization Dashboard", layout="wide")

st.title("📊 Data Cleaning & Visualization Dashboard")

st.write("Upload a CSV dataset to clean, analyze, and visualize data.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    # Load dataset
    df = pd.read_csv(
        r"C:\Users\KANUM\Downloads\archive (5)\EEG.machinelearing_data_BRMH.csv"
    )

    st.subheader(" Raw Dataset")

    st.dataframe(df.head())

    st.subheader(" Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric("Duplicates", df.duplicated().sum())

    st.subheader("❓ Missing Values")

    missing_values = df.isnull().sum()

    st.dataframe(missing_values)

    df.drop_duplicates(inplace=True)

    numeric_cols = df.select_dtypes(include=["number"]).columns

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    st.subheader(" Outlier Detection & Removal")

    numeric_df = df.select_dtypes(include=["number"])

    if not numeric_df.empty:

        Q1 = numeric_df.quantile(0.25)
        Q3 = numeric_df.quantile(0.75)

        IQR = Q3 - Q1

        outlier_condition = (numeric_df < (Q1 - 1.5 * IQR)) | (
            numeric_df > (Q3 + 1.5 * IQR)
        )

        before_rows = df.shape[0]

        df = df[~outlier_condition.any(axis=1)]

        after_rows = df.shape[0]

        removed_rows = before_rows - after_rows

        st.success(f"Removed {removed_rows} outlier rows")

    else:
        st.warning("No numeric columns found for outlier detection.")

    st.subheader(" Cleaned Dataset")

    st.dataframe(df.head())

    st.subheader("📈 Statistical Summary")

    st.dataframe(df.describe())

    st.subheader(" Correlation Heatmap")

    numeric_df = df.select_dtypes(include=["number"])

    if numeric_df.shape[1] > 1:

        fig, ax = plt.subplots(figsize=(12, 6))

        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)

        st.pyplot(fig)

    else:
        st.warning("Not enough numeric columns for correlation heatmap.")

    st.subheader("📊 Histogram")

    if len(numeric_cols) > 0:

        selected_column = st.selectbox("Select Numeric Column", numeric_cols)

        fig2, ax2 = plt.subplots(figsize=(8, 5))

        ax2.hist(df[selected_column], bins=20)

        ax2.set_xlabel(selected_column)
        ax2.set_ylabel("Frequency")
        ax2.set_title(f"Histogram of {selected_column}")

        st.pyplot(fig2)

    st.subheader("📉 Bar Chart")

    if len(numeric_cols) > 0:
        st.bar_chart(df[numeric_cols])

    st.subheader("⚪ Scatter Plot")

    if len(numeric_cols) >= 2:

        x_axis = st.selectbox("Select X-Axis", numeric_cols, key="x_axis")

        y_axis = st.selectbox("Select Y-Axis", numeric_cols, key="y_axis")

        fig3, ax3 = plt.subplots(figsize=(8, 5))

        ax3.scatter(df[x_axis], df[y_axis])

        ax3.set_xlabel(x_axis)
        ax3.set_ylabel(y_axis)

        ax3.set_title(f"{x_axis} vs {y_axis}")

        st.pyplot(fig3)

    st.subheader("⬇ Download Cleaned Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV", data=csv, file_name="cleaned_dataset.csv", mime="text/csv"
    )

else:
    st.info(" Please upload a CSV dataset to begin.")

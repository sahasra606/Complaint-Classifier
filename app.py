from pathlib import Path
import pandas as pd
import streamlit as st
from model import train_model, predict_complaint

st.set_page_config(page_title="Complaint Classifier")
st.title("Complaint Classifier")
st.caption("Identify the category of a complaint.")

# Load and train on the included CSV once, not on every button click.
@st.cache_resource
def default_model():
    df = pd.read_csv(Path(__file__).with_name("complaints.csv"))
    return train_model(df)

if "trained" not in st.session_state:
    st.session_state.trained = default_model()

# Main interface: enter a complaint and show its predicted category.
complaint = st.text_area("Enter your complaint")
if st.button("Analyze complaint", type="primary"):
    if complaint.strip():
        vectorizer, model, accuracy = st.session_state.trained
        category = predict_complaint(vectorizer, model, complaint)
        st.success(f"Category: {category}")
    else:
        st.warning("Please enter a complaint.")

# Optional: replace the training data without changing the original CSV.
with st.expander("Change dataset (optional)"):
    st.caption("Upload a labelled CSV with complaint text and categories. Do not include private customer information.")
    uploaded = st.file_uploader("Upload CSV", type="csv")

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if len(df.columns) < 2:
                raise ValueError("The CSV needs at least two columns.")
            text_col = st.selectbox("Complaint column", df.columns)
            label_col = st.selectbox("Category column",
                                     [c for c in df.columns if c != text_col])

            if st.button("Train with this dataset"):
                selected = df[[text_col, label_col]].copy()
                selected.columns = ["complaint", "category"]
                st.session_state.trained = train_model(selected)
                st.success("New model trained. Enter a complaint to use it.")
        except (ValueError, pd.errors.ParserError, UnicodeError) as error:
            st.error(f"Could not use CSV: {error}")

    if st.button("Use original dataset"):
        st.session_state.trained = default_model()
        st.success("Original model restored.")

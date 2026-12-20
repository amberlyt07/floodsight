"""Compatibility notice for the retired Streamlit entry point."""
import streamlit as st

st.set_page_config(page_title="FloodSight", layout="centered")
st.title("FloodSight")
st.write("The monitoring dashboard now uses FastAPI and React, with matched weather, source metadata and saved analyses.")
st.code("source .venv/bin/activate\npython -m src.serve", language="bash")
st.caption("Stop this Streamlit process first if it is using port 8501, then run the command from the project directory.")
st.link_button("Open FloodSight", "http://127.0.0.1:8501")

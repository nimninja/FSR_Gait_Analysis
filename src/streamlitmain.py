import streamlit as st

st.title("GaitSense", text_alignment="center")
st.write("hello world!")
file = st.file_uploader("Upload a .txt with the walking data")
st.write(file)
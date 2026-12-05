import streamlit as st

st.set_page_config(page_title="Resume ATS Analyzer", layout="wide")
st.navigation(
    [
        st.Page("ui/analyze.py", title="Analyze", default=True),
        st.Page("ui/results.py", title="Results"),
    ]
).run()

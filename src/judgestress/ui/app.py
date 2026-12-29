"""Dashboard entry point: streamlit run src/judgestress/ui/app.py"""
import streamlit as st

st.set_page_config(page_title="JudgeStress", layout="wide")

st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/dataset_manager.py", title="Dataset Manager", icon=":material/database:"),
    st.Page("views/experiment_setup.py", title="Experiment Setup", icon=":material/tune:"),
    st.Page("views/experiment_runner.py", title="Experiment Runner", icon=":material/play_circle:"),
    st.Page("views/results_explorer.py", title="Results Explorer", icon=":material/insights:"),
]).run()

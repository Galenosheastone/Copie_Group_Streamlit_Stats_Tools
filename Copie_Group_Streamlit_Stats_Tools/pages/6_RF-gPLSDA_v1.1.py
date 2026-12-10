#!/usr/bin/env python3
"""RF-guided PLS-DA: observed fit, nested feature selection, and unit-aware validation."""
import streamlit as st
from copie_stats.model_ui import analysis_page
from copie_stats.modeling import run_analysis

st.set_page_config(page_title="RF-gPLSDA",layout="wide")
analysis_page("rf")

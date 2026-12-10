#!/usr/bin/env python3
"""Submitted PLS-DA with nominal responses and nested predictive validation."""
import streamlit as st
from copie_stats.model_ui import analysis_page

st.set_page_config(page_title="PLS-DA",layout="wide")
analysis_page("pls")

"""Multipage Streamlit control centre."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from dashboard.pages import views
st.set_page_config(page_title="Traffic signal laboratory",page_icon="🚦",layout="wide")
st.sidebar.title("Traffic signal lab")
st.sidebar.caption("CDAC · Simulation control centre")
pages=[st.Page(fn,title=title) for fn,title in [(views.overview,"Project overview"),(views.live,"Live simulation"),
       (views.analytics,"Data analytics"),(views.models,"Model analytics"),(views.comparison,"Controller comparison"),
       (views.configuration,"Configuration")]]
st.navigation(pages).run()


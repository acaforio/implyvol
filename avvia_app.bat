@echo off
rem Avvia ImplyVol, l'app Streamlit (doppio clic su questo file oppure "avvia_app" dal terminale)
title ImplyVol
cd /d "%~dp0"
python -m streamlit run app\streamlit_app.py
pause

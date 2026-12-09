@echo off
cd /d "%~dp0"
.\.venv\Scripts\python -m pipeline ui --reload
pause

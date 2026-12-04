@echo off
rem Sobe o servidor do Narrador e abre a interface no navegador.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" -m narrador.server
pause

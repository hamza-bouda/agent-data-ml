@echo off
rem Lance l'interface et ouvre le navigateur
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:8000"
python serveur.py
pause

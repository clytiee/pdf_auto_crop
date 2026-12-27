@echo off
set PY="C:\Users\dingy\AppData\Local\Programs\Python\Python312\python.exe"
if not exist %PY% set PY=py -3
%PY% "%~dp0register_menu.py" uninstall
echo.
pause
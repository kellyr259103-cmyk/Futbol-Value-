@echo off
title Futbol Value - Programa de analisis de futbol
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto arranca
echo.
echo  AVISO: falta la instalacion del programa - la carpeta .venv no se encuentra.
echo  Contacta con quien te instalo el programa.
echo.
pause
exit /b 1

:arranca
echo ==================================================
echo    FUTBOL VALUE - Programa de analisis de futbol
echo ==================================================
echo.
echo  Arrancando... se abrira solo en tu navegador.
echo  Si no se abre, escribe: http://localhost:8501
echo.
echo  Para CERRAR el programa: cierra esta ventana negra.
echo.

".venv\Scripts\python.exe" -m streamlit run "app\ui.py"

echo.
echo  Programa detenido.
pause

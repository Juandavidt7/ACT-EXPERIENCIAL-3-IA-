@echo off
echo ==================================================
echo Iniciando Configuracion y Ejecucion del Proyecto...
echo ==================================================

REM Comprobar si Python esta instalado
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo Python no esta instalado o no esta en el PATH.
    echo Por favor instala Python desde python.org para continuar.
    pause
    exit /b
)

REM Crear entorno virtual si no existe
IF NOT EXIST ".venv\Scripts\activate.bat" (
    echo [1/3] Creando entorno virtual local...
    python -m venv .venv
) ELSE (
    echo [1/3] Entorno virtual detectado.
)

REM Activar entorno virtual
echo [2/3] Instalando dependencias necesarias (esto puede tardar unos momentos)...
CALL .venv\Scripts\activate.bat
pip install -r requirements.txt

REM Ejecutar la app
echo [3/3] Iniciando aplicacion...
echo ==================================================
python app.py

pause

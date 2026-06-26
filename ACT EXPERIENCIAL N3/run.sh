#!/bin/bash
echo "=================================================="
echo "Iniciando Configuracion y Ejecucion del Proyecto..."
echo "=================================================="

# Comprobar si Python esta instalado
if ! command -v python3 &> /dev/null
then
    echo "Python3 no esta instalado o no esta en el PATH."
    echo "Por favor instala Python3 para continuar."
    exit 1
fi

# Crear entorno virtual si no existe
if [ ! -f ".venv/bin/activate" ]; then
    echo "[1/3] Creando entorno virtual..."
    python3 -m venv .venv
else
    echo "[1/3] Entorno virtual detectado."
fi

# Activar e instalar dependencias
echo "[2/3] Instalando dependencias necesarias (esto puede tardar unos momentos)..."
source .venv/bin/activate
pip install -r requirements.txt

# Ejecutar la app
echo "[3/3] Iniciando aplicacion..."
echo "=================================================="
python3 app.py

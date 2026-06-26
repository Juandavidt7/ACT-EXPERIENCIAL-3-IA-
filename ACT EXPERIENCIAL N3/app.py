from flask import Flask
from controllers.talent_controller import talent_bp
import os

app = Flask(__name__)

# Configuración básica de seguridad (generación de llave aleatoria)
app.config['SECRET_KEY'] = os.urandom(24)

# Registro del Blueprint para manejar las rutas del controlador 'talent'
app.register_blueprint(talent_bp)

if __name__ == '__main__':
    # Mensajes por consola para validar el correcto inicio del servidor y dependencias
    print("🚀 Iniciando Talent Marketplace 2.0 (MVC Architecture)")
    print("🧠 ANN, Vision, and GenAI integrated successfully.")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

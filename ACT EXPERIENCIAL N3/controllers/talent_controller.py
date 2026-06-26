from flask import Blueprint, request, jsonify, render_template
from services.ai_service import AIService

talent_bp = Blueprint('talent', __name__)

# Inicialización de la instancia principal del AIService (Patrón Singleton aproximado)
# Esto carga en memoria la RNA, el Mock de Visión y el cliente de Gemini
try:
    ai_service = AIService()
except Exception as e:
    print(f"Failed to initialize AI Service: {e}")
    ai_service = None

@talent_bp.route('/')
def index():
    return render_template('index.html')

@talent_bp.route('/predict', methods=['POST'])
def predict():
    if not ai_service:
        return jsonify({'success': False, 'error': 'AI Service is not initialized. Check server logs.'})
        
    try:
        # Extracción y casteo de atributos desde la petición del formulario
        candidate_data = {
            'Exp_Anos': int(request.form.get('Exp_Anos', 0)),
            'English_Level': request.form.get('English_Level', 'Básico'),
            'Certificaciones': int(request.form.get('Certificaciones', 0)),
            'Tech_Score': int(request.form.get('Tech_Score', 0)),
            'Academic_Degree': request.form.get('Academic_Degree', 'Bachillerato')
        }
        
        # Procesamiento condicional del stream de la imagen
        image_bytes = None
        if 'image' in request.files:
            file = request.files['image']
            if file.filename != '':
                image_bytes = file.read()
                
        # Invocación de la tubería de inferencia principal
        result = ai_service.process_candidate(candidate_data, image_bytes)
        
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        print(f"Error during prediction route: {e}")
        return jsonify({'success': False, 'error': str(e)})

@talent_bp.route('/analytics')
def analytics():
    if not ai_service or not ai_service.ann_model:
        return "Model not initialized", 500
        
    dataset_html = ai_service.ann_model.get_dataset_preview()
    plot_b64 = ai_service.ann_model.generate_training_img()
    
    # Inyección de los crudos html/base64 directamente al motor de plantillas
    return render_template('analytics.html', dataset_html=dataset_html, plot_b64=plot_b64)

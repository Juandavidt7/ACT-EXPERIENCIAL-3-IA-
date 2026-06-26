import gradio as gr
from services.ai_service import AIService
from PIL import Image
import io

print("Cargando servicios de IA...")
ai_service = AIService()

def analizar_candidato(exp, ingles, certs, score, degree, image):
    # Estructuración de los datos del formulario al formato esperado por el servicio
    candidate_data = {
        'Exp_Anos': int(exp),
        'English_Level': ingles,
        'Certificaciones': int(certs),
        'Tech_Score': int(score),
        'Academic_Degree': degree
    }
    
    # Procesamiento del objeto imagen recibido desde la UI
    img_bytes = None
    if image is not None:
        # Conversión del array de numpy/PIL a bytes para la inferencia
        img_buffer = io.BytesIO()
        if isinstance(image, Image.Image):
            image.save(img_buffer, format='PNG')
        else:
            # Manejo de fallback: conversión explícita desde arreglo a objeto Image
            Image.fromarray(image).save(img_buffer, format='PNG')
        img_bytes = img_buffer.getvalue()
        
    # Delegación del flujo principal al orquestador (AIService)
    result = ai_service.process_candidate(candidate_data, img_bytes)
    
    # 1. Extracción de la clase predicha por la RNA
    area = result['prediction']['predicted_area']
    
    # 2. Parseo de los resultados del modelo de Computer Vision
    vision_text = "No se proporcionó imagen."
    if result['vision_analysis']:
        vision_text = "Elementos detectados en la imagen:\n"
        for item in result['vision_analysis']:
            vision_text += f"- {item['label']} ({item['probability']*100:.1f}%)\n"
            
    # 3. Respuesta generada por el LLM (Gemini)
    explicacion = result['explanation']
    
    # 4. Extracción de la distribución probabilística
    probs = result['prediction']['probabilities']
    
    return area, vision_text, explicacion, probs

# Definición de la estructura visual de la interfaz utilizando Gradio Blocks
with gr.Blocks(title="Talent Marketplace AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 Talent Marketplace Predictor (Gradio Interface)")
    gr.Markdown("Recomendador de talentos que integra **Red Neuronal, Visión Artificial e IA Generativa**.")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Datos del Candidato")
            exp = gr.Slider(0, 30, value=5, label="Años de Experiencia")
            score = gr.Slider(0, 100, value=85, label="Puntaje de Prueba Técnica")
            certs = gr.Number(value=2, label="Cantidad de Certificaciones")
            ingles = gr.Dropdown(['Básico', 'Intermedio', 'Avanzado', 'Nativo'], value='Intermedio', label="Nivel de Inglés")
            degree = gr.Dropdown(['Bachillerato', 'Técnico', 'Universitario', 'Maestría', 'Doctorado'], value='Universitario', label="Grado Académico")
            
            gr.Markdown("### (Opcional) Análisis Visual")
            image_input = gr.Image(type="pil", label="Foto de Entorno, Documento, etc.")
            
            btn_predict = gr.Button("Analizar Perfil", variant="primary")
            
        with gr.Column():
            gr.Markdown("### Resultados")
            out_area = gr.Textbox(label="Área Recomendada", text_align="center")
            out_vision = gr.Textbox(label="Análisis de Visión Artificial", lines=3)
            out_genai = gr.Textbox(label="Justificación (Gemini GenAI)", lines=4)
            out_json = gr.JSON(label="Probabilidades Matemáticas de la RNA")

    btn_predict.click(
        fn=analizar_candidato,
        inputs=[exp, ingles, certs, score, degree, image_input],
        outputs=[out_area, out_vision, out_genai, out_json]
    )

if __name__ == "__main__":
    demo.launch()

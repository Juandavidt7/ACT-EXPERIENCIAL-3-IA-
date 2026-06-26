import os
import google.generativeai as genai
from models.ann_model import TalentANNModel
from models.vision_model import VisionModel
from dotenv import load_dotenv

load_dotenv()

class AIService:
    def __init__(self):
        self.ann_model = TalentANNModel()
        # Carga de pesos o reentrenamiento al inicializar la clase
        self.ann_model.load_or_train()
        
        self.vision_model = VisionModel()
        
        # Inicialización y validación del cliente de la API de Gemini
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.genai_available = True
            try:
                # Instanciación del modelo ligero gemini-2.5-flash
                self.gemini = genai.GenerativeModel('gemini-2.5-flash')
            except Exception as e:
                 print(f"Error initializing Gemini Model {e}")
                 self.genai_available = False
        else:
            self.genai_available = False
            print("WARNING: GOOGLE_API_KEY not found. Explanations will not be generated via GenAI.")

    def process_candidate(self, candidate_data, image_bytes=None):
        # 1. Pase forward en la RNA para clasificación tabular
        ann_result = self.ann_model.predict(candidate_data)
        
        # 2. Evaluación de Computer Vision sobre el archivo binario
        vision_result = None
        if image_bytes:
            vision_result = self.vision_model.analyze_image(image_bytes)
            
        # 3. Construcción del Prompt y solicitud al LLM para generar la justificación
        explanation = self._generate_explanation(candidate_data, ann_result, vision_result)
        
        return {
            'prediction': ann_result,
            'vision_analysis': vision_result,
            'explanation': explanation
        }

    def _generate_explanation(self, candidate_data, ann_result, vision_result):
        if not self.genai_available:
            return "El servicio de explicación automática no está disponible (Falta API Key de Gemini)."

        predicted_area = ann_result['predicted_area']
        prob = ann_result['probabilities'].get(predicted_area, 0) * 100
        
        prompt = f"""
        Eres un asistente experto en Recursos Humanos para el área de TI.
        Acabas de analizar a un candidato con las siguientes características:
        - Años de Experiencia: {candidate_data['Exp_Anos']}
        - Nivel de Inglés: {candidate_data['English_Level']}
        - Cantidad de Certificaciones: {candidate_data['Certificaciones']}
        - Puntaje de Prueba Técnica: {candidate_data['Tech_Score']}
        - Nivel de Estudios: {candidate_data['Academic_Degree']}
        
        Nuestra Red Neuronal recomendó asignar a este candidato al área de '{predicted_area}' con una probabilidad del {prob:.2f}%.
        """
        
        if vision_result:
             labels = [item['label'] for item in vision_result]
             prompt += f"""
        Adicionalmente, el modelo de visión artificial analizó una imagen adjuntada por el candidato y detectó los siguientes elementos: {', '.join(labels)}.
             """

        prompt += """
        Por favor, genera un párrafo breve (máximo 4 líneas) explicando a un reclutador por qué este candidato fue clasificado en esta área, conectando las características del candidato con la recomendación. Sé profesional y convincente.
        """
        
        try:
            response = self.gemini.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            return f"No se pudo generar la explicación. Error del servidor de Google: {str(e)}"

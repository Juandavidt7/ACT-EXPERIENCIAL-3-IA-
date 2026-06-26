import os
import io
import google.generativeai as genai
from PIL import Image

class VisionModel:
    def __init__(self):
        # Integramos Gemini 2.5 Flash para realizar análisis real de la imagen.
        print("Gemini Vision model initializing...")
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-2.5-flash')
            print("Gemini Vision model loaded successfully.")
        else:
            self.model = None
            print("WARNING: GOOGLE_API_KEY not found. Vision model cannot function properly.")

    def analyze_image(self, image_bytes):
        if not self.model:
            return [{'label': 'Error: Missing API Key', 'probability': 1.0}]

        try:
            # Cargar los bytes de la imagen provistos por el controlador
            image = Image.open(io.BytesIO(image_bytes))
            
            # Prompt optimizado para clasificación
            prompt = "Analiza esta imagen y lista exactamente los 3 elementos más prominentes o característicos que detectes. Devuélvelos separados por comas. Sé consiso."
            
            # Inferencia con LLM multimodal
            response = self.model.generate_content([prompt, image])
            
            # Limpieza y formateo del string devuelto
            text = response.text.replace('.', '').strip()
            items = [item.strip() for item in text.split(',') if item.strip()]
            
            results = []
            for item in items[:3]:
                # Se asume alta probabilidad para los resultados generados por Gemini
                results.append({'label': item, 'probability': 0.99})
                
            return results
            
        except Exception as e:
            print(f"Error analyzing image with Gemini: {e}")
            return [{'label': 'Error in analysis', 'probability': 0.0}]

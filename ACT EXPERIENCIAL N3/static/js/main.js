document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const fileInput = document.getElementById('candidate-image');
    const imagePreview = document.getElementById('image-preview');
    const fileMsg = document.querySelector('.file-msg');
    
    // Referencias al DOM para el renderizado de resultados
    const emptyState = document.getElementById('empty-state');
    const resultsContent = document.getElementById('results-content');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('span');
    const loader = submitBtn.querySelector('.loader');

    // Lógica para la previsualización local de la imagen cargada
    fileInput.addEventListener('change', (e) => {
        if (fileInput.files && fileInput.files[0]) {
            const reader = new FileReader();
            reader.onload = function(e) {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                fileMsg.style.display = 'none';
            }
            reader.readAsDataURL(fileInput.files[0]);
        }
    });

    // Manejador del evento submit del formulario
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Activación del estado de carga (loader)
        btnText.style.display = 'none';
        loader.style.display = 'block';
        submitBtn.disabled = true;
        
        const formData = new FormData(form);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            const result = await response.json();
            
            if (result.success) {
                displayResults(result.data);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            console.error('Fetch error:', error);
            alert('Fallo en la comunicación con el servidor.');
        } finally {
            // Restauración del estado normal del botón
            btnText.style.display = 'flex';
            loader.style.display = 'none';
            submitBtn.disabled = false;
        }
    });

    function displayResults(data) {
        // Conmutación de la visibilidad de los contenedores
        emptyState.style.display = 'none';
        resultsContent.style.display = 'block';
        
        // 1. Renderizado de la predicción de la ANN
        document.getElementById('predicted-area').textContent = data.prediction.predicted_area;
        
        // Generación dinámica de las barras de probabilidad
        const probContainer = document.getElementById('probabilities-bars');
        probContainer.innerHTML = ''; // Limpiar el contenedor
        
        const probs = data.prediction.probabilities;
        for (const [area, prob] of Object.entries(probs)) {
            const percentage = (prob * 100).toFixed(1);
            
            // Asignación de estilo destacado para la clase predicha
            let color = 'var(--acc-primary)';
            if (area === data.prediction.predicted_area) {
                color = '#4ade80'; // Color de éxito para la predicción ganadora
            }

            const itemHTML = `
                <div class="prob-item">
                    <div class="prob-label">
                        <span>${area}</span>
                        <span>${percentage}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width: 0%; background: ${color}"></div>
                    </div>
                </div>
            `;
            probContainer.insertAdjacentHTML('beforeend', itemHTML);
            
            // Timeout para habilitar la transición CSS de las barras
            setTimeout(() => {
                const bars = probContainer.querySelectorAll('.prob-bar-fill');
                bars[bars.length - 1].style.width = `${percentage}%`;
            }, 50);
        }

        // 2. Renderizado de las etiquetas de Computer Vision
        const visionContainer = document.getElementById('vision-result-container');
        const visionTags = document.getElementById('vision-tags');
        
        if (data.vision_analysis && data.vision_analysis.length > 0) {
            visionContainer.style.display = 'block';
            visionTags.innerHTML = '';
            data.vision_analysis.forEach(item => {
                const li = document.createElement('li');
                li.textContent = `${item.label} (${(item.probability * 100).toFixed(1)}%)`;
                visionTags.appendChild(li);
            });
        } else {
            visionContainer.style.display = 'none';
        }

        // 3. Integración de la explicación GenAI con efecto de escritura (Typewriter)
        const element = document.getElementById('genai-explanation');
        typeWriterEffect(element, data.explanation);
    }
    
    function typeWriterEffect(element, text) {
        element.textContent = '';
        let i = 0;
        element.style.opacity = '1';
        
        function type() {
            if (i < text.length) {
                element.textContent += text.charAt(i);
                i++;
                setTimeout(type, 15); // Control de la velocidad de tipeo en ms
            }
        }
        type();
    }
});

# 🎙️ Audio Transcriber + Chat IA Local

Una aplicación web desarrollada con Streamlit que permite transcribir archivos de audio localmente y realizar consultas sobre el texto transcrito utilizando un modelo de lenguaje de Inteligencia Artificial (LLM), asegurando total privacidad ya que todo se ejecuta en tu propia máquina.

## 🎯 Características Principales

- **Transcripción de Audio Local**: Utiliza `faster-whisper` para transcribir audios con alta precisión y de forma rápida.
- **Reproductor de Audio Sincronizado**: El texto transcrito se resalta automáticamente mientras se reproduce el audio.
- **Navegación Interactiva**: Haz clic en cualquier frase de la transcripción para saltar directamente a ese momento del audio.
- **Chat con IA Local**: Integra el modelo `microsoft/phi-2` para que puedas hacer preguntas específicas sobre el contenido del audio.
- **Privacidad Total**: No se requiere conexión a internet para procesar los audios ni enviar consultas; todos los datos se procesan localmente.

## 🛠️ Requisitos del Sistema

- Python 3.8 o superior.
- Recomendado: GPU compatible con CUDA para acelerar la transcripción y el procesamiento de la IA.

## 🚀 Instalación

1. Clona este repositorio o descarga los archivos.
2. Crea un entorno virtual (opcional pero recomendado):
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Linux/Mac
   venv\Scripts\activate     # En Windows
   ```
3. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```

*Nota: Asegúrate de tener instalado PyTorch con soporte para CUDA si deseas utilizar la aceleración por hardware.*

## 💻 Uso

Para iniciar la aplicación, ejecuta el siguiente comando en tu terminal:

```bash
streamlit run app.py
```

Esto abrirá automáticamente una pestaña en tu navegador web con la interfaz de la aplicación.

### ¿Cómo usar la app?
1. Sube un archivo de audio (soporta mp3, wav, m4a, ogg, flac) desde la barra lateral.
2. Selecciona el idioma o déjalo en "Auto-detectado".
3. Haz clic en **🎯 Transcribir Audio**.
4. Una vez finalizada la transcripción, podrás reproducir el audio sincronizado con el texto.
5. Utiliza la sección **💬 Consultar a la IA** para hacer preguntas sobre la transcripción obtenida.

## 📚 Tecnologías Utilizadas

- **[Streamlit](https://streamlit.io/)**: Para la interfaz web.
- **[Faster-Whisper](https://github.com/guillaumekln/faster-whisper)**: Modelo de transcripción (STT).
- **[Transformers / Hugging Face](https://huggingface.co/)**: Para cargar el modelo `microsoft/phi-2` (LLM).
- **[PyTorch](https://pytorch.org/)**: Framework subyacente para el procesamiento de IA.
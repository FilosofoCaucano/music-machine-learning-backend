# backend/Api/views.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .Apps import MULTICLASS_MODEL  # Importar únicamente MULTICLASS_MODEL por ahora
# from .Apps import ENSEMBLE_MODEL  # Comentado para uso futuro
from Utils.Audio_procressor import audio_to_spectrogram
import numpy as np
import os

# Nuevas importaciones para el espectrograma
import matplotlib.pyplot as plt
import librosa.display
from io import BytesIO
import base64

# Lista de nombres de los instrumentos
INSTRUMENT_NAMES = [
    "Bandola", "Charango", "Guitarra", "Requinto",
    "Bombo", "Cajon", "Chajchas", "Guacharaca",
    "Ocarina", "Quena", "Toyo", "Zampoña"
]

# Nueva función: Generar espectrograma del audio
def generate_spectrogram(file_path):
    """
    Genera un espectrograma Mel y lo devuelve como una imagen en formato base64.
    """
    try:
        y, sr = librosa.load(file_path, sr=16000)  # Cargar el archivo de audio
        fig, ax = plt.subplots(figsize=(10, 4))  # Ajustar tamaño del gráfico
        
        # Crear espectrograma Mel
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_DB = librosa.power_to_db(S, ref=np.max)  # Convertir a escala logarítmica (dB)

        # Mostrar el espectrograma
        img = librosa.display.specshow(S_DB, sr=sr, x_axis='time', y_axis='mel', ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')  # Colorbar para el espectrograma
        ax.set(title="Espectrograma del Audio")

        # Guardar la imagen en un buffer y convertirla a base64
        buffer = BytesIO()
        plt.savefig(buffer, format="png", bbox_inches='tight', pad_inches=0.1)
        buffer.seek(0)
        spectrogram_base64 = base64.b64encode(buffer.read()).decode('utf-8')  # Codificar como base64
        plt.close(fig)  # Cerrar la figura para liberar memoria
        
        return spectrogram_base64

    except Exception as e:
        print(f"Error generando el espectrograma: {e}")
        return None

#Crear una grafica Waveform 

def generate_waveform(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y, color='blue')
    ax.set(title="Waveform del Audio", xlabel="Muestras", ylabel="Amplitud")

    # Guardar como imagen en base64
    buffer = BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    waveform_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close(fig)
    return waveform_base64


class AudioUploadView(APIView):
    def post(self, request):
        try:
            # 1. Validar si hay un archivo en la solicitud
            uploaded_file = request.FILES.get('file')
            if not uploaded_file:
                return Response({"error": "No se proporcionó un archivo."}, status=status.HTTP_400_BAD_REQUEST)

            # 2. Obtener el modelo seleccionado (multiclass por defecto)
            selected_model = request.POST.get('model', 'multiclass')  # Modelo por defecto
            print(f"Modelo seleccionado: {selected_model}")

            # 3. Guardar temporalmente el archivo
            temp_dir = "temp"
            os.makedirs(temp_dir, exist_ok=True)
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, 'wb') as f:
                for chunk in uploaded_file.chunks():
                    f.write(chunk)

            # 4. Convertir audio a espectrograma (datos para el modelo)
            spectrogram = audio_to_spectrogram(file_path)

            # 5. Seleccionar el modelo y hacer predicción
            # if selected_model == 'ensemble':
            #     prediction = ENSEMBLE_MODEL.predict(spectrogram)  # Comentado para implementación futura
            # else:
            prediction = MULTICLASS_MODEL.predict(spectrogram)  # Siempre usa MULTICLASS_MODEL

            # 6. Obtener el índice y las probabilidades
            predicted_class_index = np.argmax(prediction)
            probabilities = prediction[0]

            # 7. Formatear la respuesta con nombres de instrumentos
            results = [
                {"instrument": INSTRUMENT_NAMES[i], "probability": float(prob)} 
                for i, prob in enumerate(probabilities)
            ]
            predicted_instrument = INSTRUMENT_NAMES[predicted_class_index]

            # 8. Generar el espectrograma y waveform como imágenes base64
            spectrogram_image = generate_spectrogram(file_path)
            waveform_image = generate_waveform(file_path)  # Nueva función para waveform

            # 9. Limpiar el archivo temporal
            os.remove(file_path)

            # 10. Responder con los resultados, el espectrograma y waveform
            response_data = {
                "predicted_class": predicted_instrument,
                "results": results,
                "spectrogram": spectrogram_image,  # Espectrograma
                "waveform": waveform_image        # Nueva gráfica Waveform
            }
            print("Response data:", response_data)
            return Response(response_data, status=status.HTTP_200_OK)

        except Exception as e:
            print(f"Error procesando el archivo: {e}")
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


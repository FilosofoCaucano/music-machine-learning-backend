# backend/api/views/identify.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from Core.Models import AudioFile
import librosa
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
import joblib
from django.apps import apps

class IdentifyInstrumentView(APIView):
    def get(self, request, audio_id, format=None):
        try:
            # Obtener el archivo de audio
            audio_file = AudioFile.objects.get(id=audio_id)
            audio_path = audio_file.file.path

            # Cargar el audio y extraer MFCCs
            y, sr = librosa.load(audio_path, sr=22050)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1)  # Convertir en vector de características

            # Obtener el modelo seleccionado (por defecto CNN)
            selected_model = request.query_params.get('model', 'cnn')

            if selected_model == 'svm':
                # Cargar modelo SVM
                svm_model = joblib.load("ML/Models/svm_instrumentos.pkl")
                instrument_index = np.argmax(svm_model.predict([mfcc_mean]))  # Predicción
                instruments = ["Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon", "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"]
                detected_instrument = instruments[instrument_index]
                predictions = [0] * len(instruments)
                predictions[instrument_index] = 1.0  # El 100% en la clase detectada

            else:  # CNN (por defecto)
                # Procesar el audio y generar el espectrograma
                spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
                spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)
                spectrogram_resized = np.expand_dims(spectrogram_db, axis=(0, -1))  # Ajustar dimensiones

                # Cargar el modelo CNN desde la configuración de Django
                model = apps.get_app_config('Api').MULTICLASS_MODEL

                # Predicción con CNN
                predictions = model.predict(spectrogram_resized)[0]
                instruments = ["Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon", "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"]
                detected_class = np.argmax(predictions)
                detected_instrument = instruments[detected_class]

            # Crear espectrograma como imagen en Base64 (solo para CNN)
            spectrogram_image = None
            if selected_model == "cnn":
                plt.figure(figsize=(10, 4))
                librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
                plt.colorbar(format='%+2.0f dB')
                plt.title('Mel Spectrogram')
                plt.tight_layout()

                buffer = io.BytesIO()
                plt.savefig(buffer, format='png')
                buffer.seek(0)
                spectrogram_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
                plt.close()

            # Respuesta JSON con los resultados
            return Response({
                "instrument": detected_instrument,
                "probabilities": predictions.tolist(),
                "spectrogram": spectrogram_image,
                "model_used": selected_model
            }, status=status.HTTP_200_OK)

        except AudioFile.DoesNotExist:
            return Response({'error': 'Archivo de audio no encontrado.'}, status=status.HTTP_404_NOT_FOUND)
        except Exception as e:
            return Response({'error': f'Error durante la identificación: {str(e)}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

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
from django.apps import apps
from Utils.ML_Interface import identify_instrument  # 🔥 Ahora importamos la función optimizada

class IdentifyInstrumentView(APIView):
    def get(self, request, audio_id, format=None):
        try:
            # Obtener el archivo de audio desde la base de datos
            audio_file = AudioFile.objects.get(id=audio_id)
            audio_path = audio_file.file.path

            # Obtener el modelo seleccionado (por defecto CNN)
            selected_model = request.query_params.get('model', 'cnn')

            # Procesar y clasificar el audio con el modelo adecuado
            detected_instrument, predictions, spectrogram_image = identify_instrument(audio_path, selected_model)

            # Respuesta JSON con los resultados
            return Response({
                "instrument": detected_instrument,
                "probabilities": predictions,
                "spectrogram": spectrogram_image,
                "model_used": selected_model
            }, status=status.HTTP_200_OK)

        except AudioFile.DoesNotExist:
            return Response({'error': 'Archivo de audio no encontrado.'}, status=status.HTTP_404_NOT_FOUND)
        except Exception as e:
            return Response({'error': f'Error durante la identificación: {str(e)}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

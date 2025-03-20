# backend/Api/views.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.apps import apps
from Utils.ML_Interface import identify_instrument, generate_spectrogram, generate_waveform
import tempfile

class AudioUploadView(APIView):
    def post(self, request):
        try:
            # 1. Validar si hay un archivo en la solicitud
            uploaded_file = request.FILES.get('file')
            if not uploaded_file:
                return Response({"error": "No se proporcionó un archivo."}, status=status.HTTP_400_BAD_REQUEST)

            # 2. Obtener el modelo seleccionado (multiclass por defecto)
            selected_model = request.POST.get('model', 'multiclass')

            # 3. Guardar temporalmente el archivo
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                for chunk in uploaded_file.chunks():
                    temp_file.write(chunk)
                temp_file_path = temp_file.name  # Ruta del archivo temporal

            # 4. Clasificar el audio usando la función optimizada
            detected_instrument, predictions, spectrogram_image = identify_instrument(temp_file_path, selected_model)

            # 5. Generar la forma de onda
            waveform_image = generate_waveform(temp_file_path)

            # 6. Responder con los resultados, espectrograma y waveform
            response_data = {
                "predicted_class": detected_instrument,
                "results": predictions,
                "spectrogram": spectrogram_image,  # Espectrograma en base64
                "waveform": waveform_image         # Waveform en base64
            }

            return Response(response_data, status=status.HTTP_200_OK)

        except Exception as e:
            return Response({"error": f"Error procesando el archivo: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

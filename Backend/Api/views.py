# backend/Api/views.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.apps import apps
from Utils.ML_Interface import identify_instrument, generate_spectrogram, generate_waveform
import tempfile

# class AudioUploadView(APIView):
#     def post(self, request):
#         try:
#             print("📥 Recibida solicitud POST en /api/upload/")
#
#             uploaded_file = request.FILES.get('file')
#             if not uploaded_file:
#                 print("❌ No se proporcionó archivo")
#                 return Response({"error": "No se proporcionó un archivo."}, status=status.HTTP_400_BAD_REQUEST)
#
#             print("📁 Archivo recibido:", uploaded_file.name)
#             selected_model = request.POST.get('model', 'multiclass')
#             print("🤖 Modelo seleccionado:", selected_model)
#
#             with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
#                 for chunk in uploaded_file.chunks():
#                     temp_file.write(chunk)
#                 temp_file_path = temp_file.name
#                 print("💾 Archivo guardado temporalmente en:", temp_file_path)
#
#             print("🧠 Clasificando instrumento...")
#             detected_instrument, predictions, spectrogram_image = identify_instrument(temp_file_path, selected_model)
#             print("🎯 Clasificación completa:", detected_instrument)
#
#             print("🌊 Generando forma de onda...")
#             waveform_image = generate_waveform(temp_file_path)
#             print("📈 Forma de onda generada.")
#
#             response_data = {
#                 "predicted_class": detected_instrument,
#                 "results": predictions,
#                 "spectrogram": spectrogram_image,
#                 "waveform": waveform_image
#             }
#
#             print("✅ Todo procesado. Enviando respuesta...")
#             return Response(response_data, status=status.HTTP_200_OK)
#
#         except Exception as e:
#             import traceback
#             print("❌ Error interno al procesar el archivo:")
#             traceback.print_exc()
#             return Response({"error": f"Error procesando el archivo: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

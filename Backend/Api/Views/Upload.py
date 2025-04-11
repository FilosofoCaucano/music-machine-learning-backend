# backend/Api/Views/Upload.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import os
import uuid
from Core.Models import AudioFile

class AudioUploadView(APIView):
    def post(self, request, format=None):
        try:
            # Verificar si el archivo está presente
            if 'file' not in request.FILES:
                return Response({'error': 'No se encontró ningún archivo.'}, status=status.HTTP_400_BAD_REQUEST)

            audio_file = request.FILES['file']
            
            # Generar un nombre único para el archivo
            unique_filename = f"{uuid.uuid4()}_{audio_file.name}"
            file_path = os.path.join('audio/', unique_filename)

            # Guardar archivo usando Django File Storage
            saved_path = default_storage.save(file_path, ContentFile(audio_file.read()))

            # Guardar la referencia en la base de datos
            audio_instance = AudioFile.objects.create(file=saved_path)

            # Responder con el ID del audio para su posterior uso en `Identify.py`
            return Response({
                'message': 'Archivo subido exitosamente.',
                'audio_id': audio_instance.id,
                'file_url': audio_instance.file.url  # Para acceder al archivo si es necesario
            }, status=status.HTTP_201_CREATED)

        except Exception as e:
            # Aquí se imprime el error completo para hacer más fácil la depuración
            import traceback
            print("❌ Error al procesar el archivo:")
            traceback.print_exc()  # Esto te ayudará a ver más detalles en la consola
            return Response({'error': f'Error al subir el archivo, verifica: {str(e)}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

# backend/Api/Views/Upload.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from Api.Serializers import AudioFileSerializer

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import os

class AudioUploadView(APIView):
    def post(self, request, format=None):
        if 'file' not in request.FILES:
            return Response({'error': 'No se encontró ningún archivo.'}, status=status.HTTP_400_BAD_REQUEST)

        audio_file = request.FILES['file']
        file_path = os.path.join('uploads', audio_file.name)

        # Guarda el archivo en una carpeta temporal
        with open(file_path, 'wb+') as destination:
            for chunk in audio_file.chunks():
                destination.write(chunk)

        # Aquí puedes realizar el procesamiento del audio
        return Response({'message': 'Archivo subido exitosamente.'}, status=status.HTTP_201_CREATED)


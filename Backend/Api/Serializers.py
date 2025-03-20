# backend/api/serializers.py
from rest_framework import serializers
from Core.Models import AudioFile, Instrument

class AudioFileSerializer(serializers.ModelSerializer):
    file_url = serializers.SerializerMethodField()

    class Meta:
        model = AudioFile
        fields = ['id', 'file', 'uploaded_at', 'file_url']  # 🔥 Evita exponer todos los campos innecesarios

    def get_file_url(self, obj):
        """ Devuelve la URL completa del archivo de audio """
        request = self.context.get('request')
        if obj.file:
            return request.build_absolute_uri(obj.file.url) if request else obj.file.url
        return None

class InstrumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Instrument
        fields = ['id', 'name', 'type', 'description', 'origin', 'image_url']  # 🔥 Se especifican campos clave

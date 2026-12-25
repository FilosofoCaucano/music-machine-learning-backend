# backend/core/models.py
from django.db import models

class AudioFile(models.Model):
    file = models.FileField(upload_to='audio/', verbose_name="Archivo de Audio")
    uploaded_at = models.DateTimeField(auto_now_add=True, verbose_name="Fecha de Subida")

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = "Archivo de Audio"
        verbose_name_plural = "Archivos de Audio"

    def __str__(self):
        return f'Audio {self.id} - {self.file.name}'

class Instrument(models.Model):
    name = models.CharField(max_length=100, verbose_name="Nombre")
    type = models.CharField(max_length=50, choices=[('viento', 'Viento'), ('cuerda', 'Cuerda'), ('percusión', 'Percusión')], verbose_name="Tipo")
    description = models.TextField(verbose_name="Descripción")
    origin = models.CharField(max_length=100, verbose_name="Origen")
    image_url = models.URLField(blank=True, verbose_name="URL de Imagen")

    class Meta:
        ordering = ['name']
        verbose_name = "Instrumento"
        verbose_name_plural = "Instrumentos"

    def __str__(self):
        return f'{self.name} ({self.type})'

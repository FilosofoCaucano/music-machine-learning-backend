# backend/core/admin.py
from django.contrib import admin
from .models import AudioFile, Instrument

@admin.register(AudioFile)
class AudioFileAdmin(admin.ModelAdmin):
    list_display = ('id', 'file', 'uploaded_at')
    search_fields = ('file',)
    ordering = ('-uploaded_at',)

@admin.register(Instrument)
class InstrumentAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'type', 'origin')
    search_fields = ('name', 'type', 'origin')
    list_filter = ('type', 'origin')

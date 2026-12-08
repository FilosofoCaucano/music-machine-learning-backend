# backend/Api/urls.py
from django.urls import path
from Api.Views.Upload import AudioUploadView
from Api.Views.Identify import IdentifyInstrumentView

urlpatterns = [
    path('upload/', AudioUploadView.as_view(), name='audio-upload'),
    path('identify/<int:audio_id>/', IdentifyInstrumentView.as_view(), name='identify-instrument'),
]

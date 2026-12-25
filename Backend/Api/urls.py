from django.urls import path

from Api.views import AudioUploadView, IdentifyInstrumentView

urlpatterns = [
    path("upload/", AudioUploadView.as_view(), name="audio-upload"),
    path("identify/<int:audio_id>/", IdentifyInstrumentView.as_view(), name="identify-instrument"),
]

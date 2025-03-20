# backend/Api/urls.py
from django.urls import path
from Api.Views.Upload import AudioUploadView
from Api.Views.Identify import IdentifyInstrumentView
from Api.Views.Info import InstrumentInfoView

urlpatterns = [
    path('upload/', AudioUploadView.as_view(), name='audio-upload'),
    path('identify/<int:audio_id>/', IdentifyInstrumentView.as_view(), name='identify-instrument'),
    path('instrument/<int:instrument_id>/', InstrumentInfoView.as_view(), name='instrument-info'),
]

# Si `SendEmailView` existe y se necesita, agregarlo aquí:
# from Api.Views.SendEmail import SendEmailView
# urlpatterns.append(path('send-email/', SendEmailView.as_view(), name='send-email'))

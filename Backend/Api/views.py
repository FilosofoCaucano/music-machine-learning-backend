import logging

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from Core.models import AudioFile
from Utils.ML_Interface import CLASSIFIERS, INSTRUMENTS, MissingModel, identify_instrument
from Utils.Pictures import draw

log = logging.getLogger(__name__)


def error(message, code):
    return Response({"error": message}, status=code)


class AudioUploadView(APIView):
    """Guarda el audio que llega en el campo `file`."""

    def post(self, request):
        audio = request.FILES.get("file")
        if audio is None:
            return error("No se encontró ningún archivo en el campo «file».", status.HTTP_400_BAD_REQUEST)
        saved = AudioFile.objects.create(file=audio)
        return Response(
            {"message": "Archivo subido.", "audio_id": saved.id, "file_url": saved.file.url},
            status=status.HTTP_201_CREATED,
        )


class IdentifyInstrumentView(APIView):
    """Dice qué instrumento suena en un audio ya subido: ?model=cnn, ensemble o svm."""

    def get(self, request, audio_id):
        classifier = request.query_params.get("model", "cnn")
        if classifier not in CLASSIFIERS:
            return error(f"Modelo no válido. Usa uno de estos: {', '.join(CLASSIFIERS)}.", status.HTTP_400_BAD_REQUEST)
        audio = AudioFile.objects.filter(id=audio_id).first()
        if audio is None:
            return error("Archivo de audio no encontrado.", status.HTTP_404_NOT_FOUND)
        try:
            instrument, probabilities = identify_instrument(audio.file.path, classifier)
            spectrogram, waveform = draw(audio.file.path)
        except MissingModel as missing:
            return error(f"Este servidor no tiene el modelo {missing}.", status.HTTP_503_SERVICE_UNAVAILABLE)
        except Exception:
            log.exception("No se pudo leer el audio %s", audio_id)
            return error("No se pudo leer el archivo como audio.", status.HTTP_422_UNPROCESSABLE_ENTITY)
        return Response({
            "instrument": instrument,
            "instruments": INSTRUMENTS,
            "probabilities": probabilities,
            "spectrogram": spectrogram,
            "waveform": waveform,
            "model_used": classifier,
        })

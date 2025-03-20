# backend/api/views/info.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import get_object_or_404
from Core.Models import Instrument
from ..Serializers import InstrumentSerializer

def retrieve_instrument(instrument_id):
    """ Busca un instrumento en la base de datos y devuelve su información serializada """
    instrument = get_object_or_404(Instrument, id=instrument_id)
    return InstrumentSerializer(instrument).data

class InstrumentInfoView(APIView):
    def get(self, request, instrument_id, format=None):
        try:
            instrument_data = retrieve_instrument(instrument_id)
            return Response(instrument_data, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({'error': f'Error al recuperar instrumento: {str(e)}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

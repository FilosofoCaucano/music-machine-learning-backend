# backend/api/views/send_email.py
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.core.mail import send_mail
from django.conf import settings

class SendEmailView(APIView):
    def post(self, request, format=None):
        name = request.data.get('name')
        email = request.data.get('email')
        message = request.data.get('message')

        if not name or not email or not message:
            return Response({"error": "Todos los campos son requeridos."}, status=status.HTTP_400_BAD_REQUEST)

        try:
            send_mail(
                subject=f"Nuevo mensaje de {name}",
                message=f"Nombre: {name}\nCorreo: {email}\nMensaje:\n{message}",
                from_email=settings.DEFAULT_FROM_EMAIL,
                recipient_list=['william.david.correa@correounivalle.edu.co'],
                fail_silently=False,
            )
            return Response({"success": "Mensaje enviado correctamente."}, status=status.HTTP_200_OK)
        except Exception as e:
            return Response({"error": f"Error enviando el email: {str(e)}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

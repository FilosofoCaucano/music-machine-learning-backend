# backend/InstrumentoAndino/wsgi.py
import os
from django.core.wsgi import get_wsgi_application

# 🔥 Permitir cambiar entre Development y Production desde variables de entorno
os.environ.setdefault('DJANGO_SETTINGS_MODULE', os.getenv("DJANGO_SETTINGS_MODULE", "InstrumentoAndino.Settings.Development"))

application = get_wsgi_application()

# backend/InstrumentoAndino/Settings/Production.py
from .Base import *
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

DEBUG = False  # 🔥 Nunca activar DEBUG en producción

# Aquí no hay clave de respaldo: sin esta variable, el servidor no arranca.
SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]

# 🔥 Seguridad mejorada: ALLOWED_HOSTS dinámico
ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "your-domain.com").split(",")

# 🔹 Configuración de la base de datos con variables de entorno
DATABASES = {
    'default': {
        'ENGINE': os.getenv("DB_ENGINE", 'django.db.backends.postgresql'),
        'NAME': os.getenv("DB_NAME", 'your_db_name'),
        'USER': os.getenv("DB_USER", 'your_db_user'),
        'PASSWORD': os.getenv("DB_PASSWORD", 'your_db_password'),
        'HOST': os.getenv("DB_HOST", 'your_db_host'),
        'PORT': os.getenv("DB_PORT", 'your_db_port'),
    }
}

# 🔹 Seguridad mejorada: Reforzar HTTPS y Headers en producción
SECURE_BROWSER_XSS_FILTER = True
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_SSL_REDIRECT = os.getenv("SECURE_SSL_REDIRECT", "True") == "True"
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "True") == "True"
CSRF_COOKIE_SECURE = os.getenv("CSRF_COOKIE_SECURE", "True") == "True"

# 🔥 CORS más flexible con variables de entorno
CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "https://your-frontend-domain.com").split(",")

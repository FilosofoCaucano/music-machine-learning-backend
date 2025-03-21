# backend/InstrumentoAndino/Settings/Development.py
from .Base import *
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

DEBUG = True

ALLOWED_HOSTS = ['localhost', '127.0.0.1']

# 🔥 Configuración de Base de Datos usando variable de entorno
DATABASES = {
    'default': {
        'ENGINE': os.getenv("DB_ENGINE", 'django.db.backends.sqlite3'),
        'NAME': os.getenv("DB_NAME", BASE_DIR / 'db.sqlite3'),
        'USER': os.getenv("DB_USER", ""),
        'PASSWORD': os.getenv("DB_PASSWORD", ""),
        'HOST': os.getenv("DB_HOST", ""),
        'PORT': os.getenv("DB_PORT", ""),
    }
}

ROOT_URLCONF = 'InstrumentoAndino.urls'

# 🔥 CORS configurable desde variables de entorno
CORS_ALLOW_ALL_ORIGINS = os.getenv("CORS_ALLOW_ALL", "True") == "True"

# 🔹 Logging con formato mejorado para depuración
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'verbose',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'DEBUG',  # Cambia a INFO o WARNING en producción
    },
}

# 🔥 Configuración de Email con variables de entorno
EMAIL_BACKEND = 'django.core.mail.backends.smtp.EmailBackend'
EMAIL_HOST = os.getenv("EMAIL_HOST", 'smtp.gmail.com')
EMAIL_PORT = int(os.getenv("EMAIL_PORT", 587))
EMAIL_USE_TLS = os.getenv("EMAIL_USE_TLS", "True") == "True"
EMAIL_HOST_USER = os.getenv("EMAIL_HOST_USER", 'your-email@example.com')  # 🔥 Seguridad mejorada
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", 'your-email-password')  # 🔥 Seguridad mejorada
DEFAULT_FROM_EMAIL = EMAIL_HOST_USER

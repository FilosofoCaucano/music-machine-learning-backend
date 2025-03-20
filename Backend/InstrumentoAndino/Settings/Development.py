#Development.py que esta dentro del Settings dentro de InstrumentoAndino
from .Base import *

DEBUG = True

ALLOWED_HOSTS = ['localhost', '127.0.0.1']

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

ROOT_URLCONF = 'InstrumentoAndino.Urls'

CORS_ALLOW_ALL_ORIGINS = True

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'DEBUG',  # Cambia a INFO o WARNING en producción
    },
}

# Configuración de Email en Development.py
EMAIL_BACKEND = 'django.core.mail.backends.smtp.EmailBackend'
EMAIL_HOST = 'smtp.gmail.com'  # Servidor SMTP de Gmail
EMAIL_PORT = 587
EMAIL_USE_TLS = True
EMAIL_HOST_USER = 'william.david.correa@correounivalle.edu.co'  # ⚠️ Reemplázalo con tu correo real
EMAIL_HOST_PASSWORD = 'tu-contraseña'  # ⚠️ Usa variables de entorno en producción
DEFAULT_FROM_EMAIL = EMAIL_HOST_USER


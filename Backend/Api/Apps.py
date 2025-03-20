# backend/Api/Apps.py
from django.apps import AppConfig
from tensorflow.keras.models import load_model

# Carga el modelo globalmente
try:
    MULTICLASS_MODEL = load_model('Api/ML/multiclass_model.h5')
    print("Modelo cargado exitosamente.")
except Exception as e:
    MULTICLASS_MODEL = None
    print(f"Error al cargar el modelo: {e}")

class ApiConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'Api'


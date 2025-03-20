# backend/Api/Apps.py
from django.apps import AppConfig
import os

class ApiConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'Api'
    MULTICLASS_MODEL = None  # Inicializar como None

    def ready(self):
        """ Se ejecuta cuando la aplicación Django está lista """
        from tensorflow.keras.models import load_model

        # Verificar si estamos en un entorno de prueba (para no cargar modelos innecesarios)
        if os.getenv("DISABLE_MODEL_LOADING") == "True":
            print("Carga del modelo desactivada en este entorno.")
            return

        try:
            self.MULTICLASS_MODEL = load_model('Api/ML/multiclass_model.h5')
            print("Modelo CNN cargado exitosamente.")
        except Exception as e:
            print(f"Error al cargar el modelo CNN: {e}")

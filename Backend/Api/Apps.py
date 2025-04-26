from django.apps import AppConfig
import os
import joblib
from tensorflow.keras.models import load_model

class ApiConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'Api'

    def ready(self):
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ML')

        # 📦 CNN
        try:
            self.MULTICLASS_MODEL = load_model(os.path.join(model_dir, 'multiclass_model.h5'))
            print("✅ Modelo CNN cargado correctamente.")
        except Exception as e:
            self.MULTICLASS_MODEL = None
            print(f"❌ Error al cargar modelo CNN: {e}")

        # 📦 SVM
        try:
            self.SVM_MODEL = joblib.load(os.path.join(model_dir, 'svm_instrumentos.pkl'))
            print("✅ Modelo SVM cargado correctamente.")
        except Exception as e:
            self.SVM_MODEL = None
            print(f"❌ Error al cargar modelo SVM: {e}")

        # 📦 Ensemble (.h5 ahora)
        try:
            self.ENSEMBLE_MODEL = load_model(os.path.join(model_dir, 'modelo_ensamblado.h5'))
            print("✅ Modelo Ensamblado .h5 cargado correctamente.")
        except Exception as e:
            self.ENSEMBLE_MODEL = None
            print(f"❌ Error al cargar modelo ensamblado: {e}")

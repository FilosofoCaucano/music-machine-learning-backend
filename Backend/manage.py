#!/usr/bin/env python
import os
import sys

def main():
    """Punto de entrada para la gestión de Django."""
    # 🔥 Permitir cambiar entre Development y Production con variables de entorno
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', os.getenv("DJANGO_SETTINGS_MODULE", "InstrumentoAndino.Settings.Development"))

    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        msg = (
            "No se pudo importar Django. ¿Está instalado y disponible en PYTHONPATH?\n"
            "Asegúrate de que tu entorno virtual está activado con:\n\n"
            "    source venv/bin/activate  (Mac/Linux)\n"
            "    venv\\Scripts\\activate   (Windows)\n\n"
            "Si el problema persiste, instala Django con:\n\n"
            "    pip install django"
        )
        raise ImportError(msg) from exc
    
    execute_from_command_line(sys.argv)

if __name__ == '__main__':
    main()

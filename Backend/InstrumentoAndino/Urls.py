# backend/InstrumentoAndino/urls.py
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.http import HttpResponse  # 🔥 Import para la ruta base

urlpatterns = [
    path('', lambda request: HttpResponse(
        "<h1>🎵 Bienvenido al Backend de Instrumentos Andinos 🎵</h1>"
        "<p>Todo está funcionando correctamente. Prueba las rutas en <code>/api/</code></p>"
    )),
    path('admin/', admin.site.urls),
    path('api/', include('Api.urls')),  # API principal
]

# 🔥 Manejo de archivos en modo desarrollo
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

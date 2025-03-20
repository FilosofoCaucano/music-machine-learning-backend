# backend/InstrumentoAndino/urls.py
from django.contrib import admin
from django.urls import path, include
from django.http import HttpResponse

urlpatterns = [
    path('', lambda request: HttpResponse("<h1>Bienvenido al backend</h1>")),
    path('admin/', admin.site.urls),
    path('api/', include('Api.Urls')),
]




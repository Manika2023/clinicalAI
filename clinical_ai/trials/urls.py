from django.urls import path
from .views import ClinicalTrialQueryAPI

urlpatterns = [
    path("ask/", ClinicalTrialQueryAPI.as_view(), name="ask-clinical-trial"),
]

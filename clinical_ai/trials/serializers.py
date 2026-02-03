# serializers = Django REST Framework module for validating and transforming data
# it can also transform python objects to JSON and vice versa
from rest_framework import serializers


# Serializer for Incoming Clinical Trial Questions

class QuerySerializer(serializers.Serializer):
    """
    This serializer validates the incoming API request body.

    Expected JSON input:
    {
        "question": "What trials focus on lung cancer treatment?"
    }

    It ensures:
    - The 'question' field exists
    - The field is a string
    """

    # CharField = ensures input is text
    # Required by default, so request must include this field
    question = serializers.CharField()

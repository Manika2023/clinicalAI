# APIView = Base class for handling HTTP requests in Django REST Framework
from rest_framework.views import APIView

# Response = Used to send JSON responses back to the client
from rest_framework.response import Response

# status = Provides standard HTTP status codes (200, 400, etc.)
from rest_framework import status

# Serializer to validate incoming request data (ensures "question" exists)
from .serializers import QuerySerializer

# Function from your LLM service that runs the RAG pipeline
from .llm_services import ask_question



# API Endpoint: Clinical Trial Question Answering
class ClinicalTrialQueryAPI(APIView):
    """
    This API endpoint receives a clinical trial question from a client,
    sends it to the RAG pipeline, and returns:
    - Generated answer
    - Source trial documents used to create the answer
    """

    def post(self, request):
        """
        Handles POST requests.
        Expected input (JSON):
        {
            "question": "What trials studied lung cancer?"
        }
        """

        # Validate request data using serializer
        serializer = QuerySerializer(data=request.data)

        # Check if request data is valid
        if serializer.is_valid():
            # Extract validated question text
            question = serializer.validated_data["question"]

            # Send question to the Retrieval-Augmented Generation system
            answer, sources = ask_question(question)

            # Print to server logs (useful for debugging, remove in production)
            print("Answer:", answer)
            print("Sources:", sources)

            # Send JSON response back to the client
            return Response({
                "answer": answer,     # LLM-generated answer
                "sources": sources    # Clinical trial texts used as evidence
            }, status=status.HTTP_200_OK)

        # If input validation fails, return error details
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

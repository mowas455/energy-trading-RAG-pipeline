#!/bin/bash

# Start the FastAPI server
echo "Starting Energy Trading RAG API..."
echo "API will be available at http://localhost:8000"
echo "Docs available at http://localhost:8000/docs"
echo ""

python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
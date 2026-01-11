#!/bin/bash

# Run ingestion script
#python ingest.py

# Start the FastAPI app
exec uvicorn main:app --host 0.0.0.0 --port 8000 --reload

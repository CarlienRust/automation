# Use a lightweight Python base image
FROM python:3.10-slim
ENV PYTHONPATH=/root/llama-rag-bot/app

# Set working directory inside the container
WORKDIR /root/llama-rag-bot/app

# Copy only requirements first for caching
COPY app/requirements.txt .

# Install system dependencies and Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /root/.cache /tmp/*

# Copy the rest of the code
COPY app/ .

# Expose FastAPI port
EXPOSE 8000

# Run the FastAPI app with Uvicorn
CMD ["./start.sh", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

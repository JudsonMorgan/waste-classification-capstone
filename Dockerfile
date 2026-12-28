FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install CPU-only PyTorch and torchvision
RUN python -m pip install --no-cache-dir \
    --timeout=180 --retries=5 \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install API dependencies
COPY requirements-api.txt .

RUN python -m pip install --no-cache-dir \
    --timeout=180 --retries=5 \
    -r requirements-api.txt

COPY app.py .
COPY models/ ./models/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
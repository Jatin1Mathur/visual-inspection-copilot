FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VIC_DETECTOR=/app/models/detector.onnx
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY knowledge ./knowledge
# Train the models first (see README); the image serves them.
COPY models/classifier.pt models/detector.onnx ./models/

EXPOSE 8000
CMD ["uvicorn", "vic.api:app", "--host", "0.0.0.0", "--port", "8000"]

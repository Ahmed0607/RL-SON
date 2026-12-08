FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install CPU-only PyTorch first to keep the container small & fast
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt fastapi "uvicorn[standard]"

COPY src ./src
COPY data ./data
COPY models ./models
COPY results ./results
COPY gui ./gui

RUN pip install --no-cache-dir --no-deps -e .

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn gui.backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]

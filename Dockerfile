# Cognitix in one container: the FastAPI server also serves the built web UI on port 8000.

# --- web UI build -----------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- server -----------------------------------------------------------------
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COGNITIX_DATA_DIR=/app/data \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/app/data/ultralytics
# ffmpeg: browser previews of clips; libgl/libglib: opencv-python pulled in by ultralytics.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt backend/requirements-ml.txt backend/
# CPU-only torch wheels keep the image small (the default PyPI wheels bundle CUDA).
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      -r backend/requirements.txt -r backend/requirements-ml.txt
COPY backend/ backend/
COPY scripts/ scripts/
COPY --from=web /web/dist web/dist
RUN useradd --create-home --uid 1000 cognitix && mkdir -p /app/data && chown -R cognitix /app/data
USER cognitix
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "cognitix.api:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]

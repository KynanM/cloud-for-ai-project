# The API on Render, built from GitHub (lab 9, part 5). models/ is not in git, so the build stage
# trains the model. If a quality gate fails, src.train stops, the build fails, and the previous
# version stays live.
FROM python:3.13.14-slim AS build
# Same thread limit as the running API: the latency gate in src.train must measure what runs live
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
RUN python -m venv /venv
WORKDIR /app
COPY requirements.lock .
RUN /venv/bin/pip install --no-cache-dir --require-hashes -r requirements.lock
COPY src/ src/
COPY configs/ configs/
COPY data/hotel_bookings.csv data/
RUN /venv/bin/python -m src.train

# The image that runs: no training data, not as root.
FROM python:3.13.14-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build /venv /venv
COPY --from=build /app/models models/
COPY src/ src/
COPY configs/ configs/
RUN mkdir logs && chown app:app logs
USER app
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OVERBOOKING_LOG_FORMAT=json
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

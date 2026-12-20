FROM python:3.12-slim
WORKDIR /service
ENV PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir uv==0.13.15 && \
    uv pip install --system --no-cache --torch-backend cpu -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--no-access-log"]

FROM ghcr.io/mlflow/mlflow:v3.5.1
WORKDIR /app
COPY main.py .
EXPOSE 8000
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.13-slim
WORKDIR /app
COPY foundation-model-research/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY foundation-model-research /app/foundation-model-research
WORKDIR /app/foundation-model-research
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "scripts.api:app", "--host", "0.0.0.0", "--port", "8000"]

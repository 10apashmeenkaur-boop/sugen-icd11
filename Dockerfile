FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY coder/ ./coder/
COPY data/mms-2026-01.json ./data/mms-2026-01.json
COPY data/index/ ./data/index/

ENTRYPOINT ["python", "-m", "coder"]

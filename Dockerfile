FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Africa/Nairobi \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements-bot-linux.txt .
RUN pip install --no-cache-dir --no-deps -r requirements-bot-linux.txt \
    && pip install --no-cache-dir "rpyc==5.3.1" "plumbum==1.7.0" "numpy==1.26.4" "pandas>=2.1,<3" "pyparsing>=3.1,<4" \
    && pip install --no-cache-dir "requests>=2.31" "python-dotenv>=1.0"

COPY config.py main.py ./
COPY core ./core
COPY strategy ./strategy
COPY scripts ./scripts
COPY data ./data
COPY models ./models

RUN mkdir -p /app/logs /app/state

CMD ["python", "main.py", "--max-seconds", "0"]

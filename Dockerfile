FROM python:3.12-slim

# libgomp is needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY data ./data
COPY tests ./tests

ENV ERP_DB_PATH=/tmp/erp.sqlite3 \
    MODEL_BASE_URL=http://host.docker.internal:11434/v1

EXPOSE 8000
# Default: serve the legacy ERP mock. See docker-compose.yml for the benchmark runner.
CMD ["uvicorn", "guardrail_bench.erp.app:app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

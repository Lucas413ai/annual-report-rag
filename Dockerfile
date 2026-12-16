FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
    EMBEDDING_MODEL=hashing-char-ngram-v1 RERANKER_MODEL=none \
    RAG_WORK_DIR=/work RAG_ZH_PDF_DIR=/reports HOME=/work
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --home-dir /work --uid 10001 assistant
WORKDIR /app
COPY requirements-local.txt requirements-feishu.txt ./
RUN python -m pip install --no-cache-dir -r requirements-local.txt -r requirements-feishu.txt
COPY src ./src
COPY app ./app
COPY run_finance.py run_chunking.py run_indexing.py ./
USER assistant
CMD ["python", "-m", "app.local_chat"]

FROM python:3.12-slim
WORKDIR /workspace/qlib-quant-research
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN --mount=type=cache,target=/var/cache/apt/archives,sharing=locked \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get -o Acquire::Retries=4 update && \
    apt-get -o Acquire::Retries=4 install -y --no-install-recommends \
    build-essential git libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . .
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --timeout 120 -e . && \
    python -m pip check
CMD ["python", "scripts/run_experiment.py", "--config", "configs/experiments/icir_weight.yaml"]

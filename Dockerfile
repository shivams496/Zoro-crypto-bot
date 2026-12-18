FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app

ARG INSTALL_MODELS=0
COPY requirements.txt requirements-models.txt ./
RUN if [ "$INSTALL_MODELS" = "1" ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' && \
      pip install --no-cache-dir -r requirements-models.txt; \
    else pip install --no-cache-dir -r requirements.txt; fi

RUN useradd --create-home --uid 1000 zoro && chown zoro:zoro /app
COPY --chown=zoro:zoro . .
RUN sed -i 's/\r$//' start.sh && bash -n start.sh && \
    chmod +x start.sh && mkdir -p /app/data && chown zoro:zoro /app/data
ARG GIT_REVISION=""
ENV ZORO_REVISION=$GIT_REVISION \
    DATABASE_URL=sqlite:////app/data/zoro_live.db \
    ZORO_TRADE_LOG=/app/data/zoro_trade_log.json
USER zoro

EXPOSE 7860
CMD ["./start.sh"]

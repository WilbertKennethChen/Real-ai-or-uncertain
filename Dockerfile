FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

RUN pip install --no-cache-dir numpy pillow onnxruntime

COPY --chown=user src/ ./src/
COPY --chown=user scripts/validation.py ./scripts/validation.py
COPY --chown=user models/screen/ ./models/screen/
COPY --chown=user docs/member3/results/scores.jsonl ./docs/member3/results/scores.jsonl
COPY --chown=user docs/member4/results/ ./docs/member4/results/

USER user
EXPOSE 7860

CMD ["python", "-m", "src.demo", "--host", "0.0.0.0", "--public"]

FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && useradd --create-home --shell /bin/sh appuser
USER appuser

EXPOSE 8765
ENTRYPOINT ["fireweed-guard-triage"]
CMD ["--demo", "--host", "0.0.0.0", "--port", "8765"]

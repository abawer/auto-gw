FROM python:3.12-slim
WORKDIR /app
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://opencode.ai/install | bash \
 && ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode
COPY server.py .
ENV PYTHONDONTWRITEBYTECODE=1
ENV OPENCODE_COMMAND=/usr/local/bin/opencode
CMD ["python3", "server.py"]

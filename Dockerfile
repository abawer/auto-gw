FROM python:3.12-slim
WORKDIR /app
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tar \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://opencode.ai/install | bash \
 && ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode \
 && curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_NON_INTERACTIVE=1 sh \
 && ln -sf /root/.local/bin/codex /usr/local/bin/codex
COPY src ./src
ENV PYTHONDONTWRITEBYTECODE=1
ENV OPENCODE_COMMAND=/usr/local/bin/opencode
ENV CODEX_COMMAND=/usr/local/bin/codex
CMD ["python3", "-m", "src.gateway.serve"]

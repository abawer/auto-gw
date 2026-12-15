FROM python:3.12-slim
WORKDIR /app
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tar xz-utils \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://opencode.ai/install | bash \
 && ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode \
 && curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_NON_INTERACTIVE=1 sh \
 && ln -sf /root/.local/bin/codex /usr/local/bin/codex \
 && NODE_ARCH="$(uname -m | sed 's/x86_64/x64/;s/aarch64/arm64/')" \
 && curl -fsSL "https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-${NODE_ARCH}.tar.xz" \
    | tar -xJ -C /usr/local --strip-components=1 \
 && npm install -g free-pi-cli@0.6.35 @earendil-works/pi-coding-agent@1.10.0
COPY src ./src
ENV PYTHONDONTWRITEBYTECODE=1
ENV OPENCODE_COMMAND=/usr/local/bin/opencode
ENV CODEX_COMMAND=/usr/local/bin/codex
ENV FREEPI_COMMAND=/usr/local/bin/pi
ENV PI_CODING_AGENT_DIR=/root/freepi-agent
CMD ["python3", "-m", "src.gateway.serve"]

# syntax=docker/dockerfile:1

FROM debian:bookworm-slim AS source
ARG FREEBUFF_COMMIT=f3bc7bed37db695f8269b7b0c16b32025e474de8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl patch \
 && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /src \
 && curl -fsSL --retry 3 \
      "https://github.com/HengXin666/freebuff-proxy/archive/${FREEBUFF_COMMIT}.tar.gz" \
    | tar -xz --strip-components=1 -C /src
COPY sse-empty-lines.patch /tmp/sse-empty-lines.patch
RUN patch --batch --forward -d /src -p1 < /tmp/sse-empty-lines.patch

FROM node:22-slim
ARG BUN_VERSION=1.4.2
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl unzip ca-certificates \
 && curl -fsSL -o /tmp/bun.zip \
      "https://github.com/oven-sh/bun/releases/download/bun-v${BUN_VERSION}/bun-linux-x64.zip" \
 && unzip -q -o /tmp/bun.zip -d /tmp \
 && mkdir -p /opt/bun \
 && cp /tmp/bun-linux-x64/bun /opt/bun/bun \
 && chmod 0755 /opt/bun/bun \
 && /opt/bun/bun --version \
 && rm -rf /tmp/bun.zip /tmp/bun-linux-x64 \
 && apt-get purge -y --auto-remove unzip \
 && rm -rf /var/lib/apt/lists/*

RUN setpriv --version > /dev/null \
 && node -e "process.exit(0)" \
 && npm config set update-notifier false

ENV NODE_ENV=production \
    FREEBUFF_PROXY_DATA_DIR=/data \
    FREEBUFF_PROXY_CONFIG=/data/config.yaml \
    FREEBUFF_BUN_BIN=/opt/bun/bun \
    NO_PROXY=127.0.0.1,localhost,172.16.0.0/12 \
    npm_config_update_notifier=false

WORKDIR /app
COPY --from=source /src/package.json /src/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund \
 && npm cache clean --force
COPY --from=source /src/ ./
RUN chmod -R a+rX /app \
 && chmod 0755 /app/docker-entrypoint.sh \
 && /opt/bun/bun --version > /dev/null

VOLUME ["/data"]
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e "require('http').get('http://127.0.0.1:'+(process.env.FREEBUFF_PROXY_PORT||8787)+'/healthz',r=>process.exit(r.statusCode===200?0:1)).on('error',()=>process.exit(1))"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["node", "bin/serve.ts"]

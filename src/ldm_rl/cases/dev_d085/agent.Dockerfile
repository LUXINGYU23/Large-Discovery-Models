FROM node:24-bookworm-slim AS node
FROM ldm-discovery-bench100:d085
RUN sed -i 's|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends e2fsprogs procps \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm install --global @earendil-works/pi-coding-agent@0.85.1 \
    && npm cache clean --force
ENV CURL_CA_BUNDLE=/run/gondolin/ca-certificates.crt \
    NODE_EXTRA_CA_CERTS=/etc/gondolin/mitm/ca.crt \
    REQUESTS_CA_BUNDLE=/run/gondolin/ca-certificates.crt \
    SSL_CERT_FILE=/run/gondolin/ca-certificates.crt \
    TMPDIR=/tmp \
    UV_CACHE_DIR=/tmp/.cache/uv \
    UV_SYSTEM_CERTS=true \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/tmp/.local/share
WORKDIR /workspace

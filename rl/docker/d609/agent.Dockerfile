ARG NODE_IMAGE=node:24.7.0-bookworm-slim
ARG BASE_IMAGE=ldmrl-d609-blackbox:v1

FROM ${NODE_IMAGE} AS node_stage

FROM ${BASE_IMAGE}
ARG DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/debian
ARG NPM_REGISTRY=https://registry.npmjs.org

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends procps e2fsprogs \
    && rm -rf /var/lib/apt/lists/*

COPY --from=node_stage /usr/local/bin/node /usr/local/bin/node
COPY --from=node_stage /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm

RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm install --global --registry="${NPM_REGISTRY}" @earendil-works/pi-coding-agent@0.85.1 \
    && npm cache clean --force \
    && chmod -R a+rX /usr/local/lib/node_modules \
    && test ! -e /opt/bench \
    && node --version | grep -q '^v24\.' \
    && test "$(pi --version | tr -d '[:space:]')" = "0.85.1"

ENV TMPDIR=/tmp \
    UV_CACHE_DIR=/tmp/.cache/uv \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/tmp/.local/share \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /workspace
CMD ["sleep", "infinity"]

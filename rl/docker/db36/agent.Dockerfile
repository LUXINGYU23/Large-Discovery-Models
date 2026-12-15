ARG NODE_IMAGE=node:24.7.0-bookworm-slim
FROM ${NODE_IMAGE} AS node_stage

FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG NPM_REGISTRY=https://registry.npmjs.org

RUN sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libxrender1 libxext6 libexpat1 libglib2.0-0 libgl1 procps e2fsprogs \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --index-url "${UV_INDEX_URL}" \
       numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 scikit-learn==1.6.1 rdkit==2024.9.6 networkx==3.4.2 'opencv-python-headless>=4.11' \
    && pip install --no-cache-dir --index-url "${UV_INDEX_URL}" --no-deps imageruler==0.3.0

COPY --from=node_stage /usr/local/bin/node /usr/local/bin/node
COPY --from=node_stage /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm install --global --registry="${NPM_REGISTRY}" @earendil-works/pi-coding-agent@0.85.1 \
    && npm cache clean --force \
    && chmod -R a+rX /usr/local/lib/node_modules \
    && mkdir -p /workspace \
    && chmod 1777 /workspace /tmp \
    && test ! -e /opt/bench && test ! -e /opt/db_tasks \
    && node --version | grep -q '^v24\.' \
    && test "$(pi --version | tr -d '[:space:]')" = '0.85.1' \
    && python -c 'import numpy, scipy, pandas, sklearn, rdkit, networkx, cv2, imageruler'
ENV TMPDIR=/tmp UV_CACHE_DIR=/tmp/.cache/uv XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config XDG_DATA_HOME=/tmp/.local/share \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /workspace
CMD ["sleep", "infinity"]

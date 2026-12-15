ARG NODE_IMAGE=node:24.7.0-bookworm-slim

FROM ${NODE_IMAGE} AS extrabin_default
RUN mkdir -p /out && touch /out/.keep

# Override via `--build-context extrabin=<dir>` containing an optional `delta-cli` binary.
FROM scratch AS extrabin
COPY --from=extrabin_default /out /

FROM ${NODE_IMAGE} AS harness_build
ARG NPM_REGISTRY=https://registry.npmjs.org
WORKDIR /build/harnesses/pi
COPY harnesses/pi/package.json harnesses/pi/package-lock.json ./
RUN npm ci --registry="${NPM_REGISTRY}"
COPY harnesses/pi/tsconfig.json ./
COPY harnesses/pi/src ./src
RUN npm run build \
    && npm prune --omit=dev --no-audit --no-fund --offline \
    && node -e "const v = require('./node_modules/@earendil-works/pi-coding-agent/package.json').version; if (v !== '0.85.1') { console.error('unexpected pi version:', v); process.exit(1); }"

FROM ${NODE_IMAGE}
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
ARG NPM_REGISTRY=https://registry.npmjs.org
ARG UV_PYTHON_INSTALL_MIRROR=""
ARG LDM_RL_COMMIT=unknown

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        gzip \
        libexpat1 \
        libxext6 \
        libxrender1 \
        procps \
        python3 \
        python3-pip \
        tar \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages -i "${UV_INDEX_URL}" uv \
    && rm -rf /root/.cache/pip

RUN set -eu; \
    export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8 UV_PYTHON_INSTALL_DIR=/opt/python; \
    if [ -n "${UV_PYTHON_INSTALL_MIRROR}" ]; then \
        export UV_PYTHON_INSTALL_MIRROR; \
    else \
        unset UV_PYTHON_INSTALL_MIRROR; \
    fi; \
    uv python install 3.12; \
    chmod -R a+rX /opt/python

WORKDIR /opt/ldm-rl

# Copy only explicit source trees and example configs to exclude .git, .venv, tests, credentials, tmp/, and private data.
COPY pyproject.toml README.md LICENSE /opt/ldm-rl/
COPY ldm_tts /opt/ldm-rl/ldm_tts
COPY rl/pyproject.toml rl/README.md /opt/ldm-rl/rl/
COPY rl/src /opt/ldm-rl/rl/src
COPY rl/config/deploy.example.yaml rl/config/providers.example.yaml rl/config/remote.example.yaml /opt/ldm-rl/rl/config/
COPY rl/scripts /opt/ldm-rl/rl/scripts
RUN rm -f /opt/ldm-rl/rl/scripts/sync_db36_public.py /opt/ldm-rl/rl/scripts/sync_db87_public.py /opt/ldm-rl/rl/scripts/sync_db50_public.py
COPY rl/docker/db36/controller_probe.py /opt/ldm-rl/rl/docker/db36/controller_probe.py
COPY rl/tools/pi_normalize/package.json rl/tools/pi_normalize/package-lock.json rl/tools/pi_normalize/normalize.mjs /opt/ldm-rl/rl/tools/pi_normalize/
COPY harnesses/pi/package.json harnesses/pi/package-lock.json harnesses/pi/tsconfig.json harnesses/pi/policy_runner.py /opt/ldm-rl/harnesses/pi/
COPY harnesses/pi/src /opt/ldm-rl/harnesses/pi/src
COPY --from=harness_build /build/harnesses/pi/dist /opt/ldm-rl/harnesses/pi/dist
COPY --from=harness_build /build/harnesses/pi/node_modules /opt/ldm-rl/harnesses/pi/node_modules

RUN set -eu; \
    export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8; \
    export UV_PYTHON_INSTALL_DIR=/opt/python UV_DEFAULT_INDEX="${UV_INDEX_URL}"; \
    uv venv --python 3.12 /opt/ldm-rl/.venv; \
    uv pip install --python /opt/ldm-rl/.venv/bin/python --no-cache \
        -e /opt/ldm-rl \
        -e "/opt/ldm-rl/rl[s3,postgres]" \
        "rdkit>=2024.9" \
        "pytest>=8,<9"; \
    rm -rf /root/.cache/uv /root/.cache/pip

RUN cd /opt/ldm-rl/rl/tools/pi_normalize \
    && npm ci --registry="${NPM_REGISTRY}" \
    && npm cache clean --force

COPY --from=extrabin / /tmp/extrabin/
RUN if [ -f /tmp/extrabin/delta-cli ]; then \
        install -m 0755 /tmp/extrabin/delta-cli /usr/local/bin/delta-cli; \
    fi \
    && rm -rf /tmp/extrabin

ENV PATH="/opt/ldm-rl/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
    LDM_RL_COMMIT="${LDM_RL_COMMIT}" \
    RES_OPTIONS="ndots:1 timeout:1 attempts:5"

RUN python3 --version | grep -q '^Python 3\.12\.' \
    && node --version | grep -q '^v24\.' \
    && git --version >/dev/null \
    && python3 -c "import ldm_rl, ldm_tts, yaml, aiohttp, numpy, boto3, zstandard, psycopg, pytest" \
    && python3 -c "from rdkit import Chem; assert Chem.MolToSmiles(Chem.MolFromSmiles('CCO')) == 'CCO'" \
    && test -f /opt/ldm-rl/harnesses/pi/dist/main.js \
    && node -e "const v = require('/opt/ldm-rl/harnesses/pi/node_modules/@earendil-works/pi-coding-agent/package.json').version; if (v !== '0.85.1') process.exit(1);" \
    && test -d /opt/ldm-rl/rl/tools/pi_normalize/node_modules \
    && test ! -e /opt/bench \
    && test ! -e /opt/ldm-rl/rl/docker/db36/scorer_manifest.json \
    && test ! -e /opt/ldm-rl/rl/scripts/sync_db36_public.py

WORKDIR /opt/ldm-rl/rl
CMD ["sleep", "infinity"]

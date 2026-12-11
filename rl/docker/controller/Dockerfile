# Generic RL controller image (build from repository root):
#   Local / Docker controller (no delta-cli needed):
#     docker build -f rl/docker/controller/Dockerfile -t ldmrl-controller:v1 .
#   Delta Infra cloud controller (delta-cli is required for DeltaCliSandbox and
#   gateway `sandbox_expose`):
#     docker build --build-context extrabin=/path/to/dir-containing-delta-cli \
#       -f rl/docker/controller/Dockerfile -t ldmrl-controller:v1 .
# Default Node image satisfies harnesses/pi engines.node >=22.15.
# Optional mirror overrides: --build-arg DEBIAN_MIRROR=... --build-arg UV_INDEX_URL=...
# Runtime Discovery Suite note: for cases that depend on Discovery Suite (for example
# dev_d085 or dev_d313), mount a read-only Discovery Suite directory at runtime on
# Docker (e.g. -v /path/to/ds:/opt/ds:ro -e PYTHONPATH=/opt/ds), or stage it read-only
# into /opt/ds inside a Delta controller sandbox and prepend /opt/ds to PYTHONPATH.
# Never bake private Discovery Suite packages or credentials into this image.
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
ARG DEBIAN_MIRROR=http://deb.debian.org/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG NPM_REGISTRY=https://registry.npmjs.org
ARG UV_PYTHON_INSTALL_MIRROR=""
ARG LDM_RL_COMMIT=unknown

RUN if [ -f /etc/apt/sources.list.d/debian.sources ] && [ "${DEBIAN_MIRROR}" != "http://deb.debian.org/debian" ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        gzip \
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
COPY rl/docker/controller /opt/ldm-rl/rl/docker/controller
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
    && node -e "const [maj, min] = process.versions.node.split('.').map(Number); if (maj < 22 || (maj === 22 && min < 15)) { console.error('node >=22.15 required:', process.versions.node); process.exit(1); }" \
    && git --version >/dev/null \
    && python3 -c "import ldm_rl, ldm_tts, ldm_rl.sandbox.delta, ldm_tts.sandbox.delta, yaml, aiohttp, numpy, boto3, zstandard, psycopg, pytest; assert ldm_rl.sandbox.delta is ldm_tts.sandbox.delta" \
    && test -f /opt/ldm-rl/harnesses/pi/dist/main.js \
    && node -e "const v = require('/opt/ldm-rl/harnesses/pi/node_modules/@earendil-works/pi-coding-agent/package.json').version; if (v !== '0.85.1') process.exit(1);" \
    && test -d /opt/ldm-rl/rl/tools/pi_normalize/node_modules \
    && test ! -e /opt/bench

WORKDIR /opt/ldm-rl/rl
CMD ["sleep", "infinity"]

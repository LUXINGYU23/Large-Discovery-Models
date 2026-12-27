ARG BASE_IMAGE=bio-agent:v1
FROM ${BASE_IMAGE}

ARG DEBIAN_MIRROR=https://deb.debian.org/debian
ARG NPM_REGISTRY=https://registry.npmjs.org

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g; s|https://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends e2fsprogs \
    && rm -rf /var/lib/apt/lists/* \
    && npm install --global --registry="${NPM_REGISTRY}" @earendil-works/pi-coding-agent@0.85.1 \
    && npm cache clean --force \
    && chmod -R a+rX /usr/local/lib/node_modules \
    && mkdir -p /workspace \
    && chmod 1777 /workspace /tmp \
    && node --version | grep -q '^v24\.' \
    && test "$(pi --version | tr -d '[:space:]')" = "0.85.1" \
    && python3 -c 'import numpy, scipy, pandas, sklearn, matplotlib, Bio, gemmi, jsonschema' \
    && test ! -e /opt/bench \
    && test ! -e /opt/absolut \
    && test ! -e /assets \
    && test ! -e /models

WORKDIR /workspace
CMD ["sleep", "infinity"]

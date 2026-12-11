FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG CONDA_FORGE_CHANNEL=conda-forge
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends ca-certificates bzip2 libxrender1 libxext6 libexpat1 libgfortran5 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY support/common/micromamba-linux-64.tar.bz2 /tmp/micromamba.tar.bz2
RUN tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba && micromamba create -y -p /opt/xtb -c "$CONDA_FORGE_CHANNEL" --override-channels xtb=6.8.0 && micromamba clean -a -y && rm -f /usr/local/bin/micromamba /tmp/micromamba.tar.bz2
RUN python -m venv /opt/venvs/pyscf28 && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/pyscf28/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.8.0
RUN python -m venv /opt/venvs/pyscf215 && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/pyscf215/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.15.1
RUN python -m venv /opt/venvs/tartarus && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/tartarus/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.8.0 morfeus-ml geodesic-interpolate pyberny geometric loguru xtb wurlitzer scikit-learn
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/tartarus/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" typing_extensions
COPY support/D790/polanyi.tar.gz /tmp/polanyi.tar.gz
RUN mkdir -p /tmp/polanyi && tar -xzf /tmp/polanyi.tar.gz -C /tmp/polanyi --strip-components=1 && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/tartarus/bin/pip install --no-cache-dir --no-deps -i "$UV_INDEX_URL" /tmp/polanyi && rm -rf /tmp/polanyi /tmp/polanyi.tar.gz
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

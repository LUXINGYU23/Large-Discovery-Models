FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG CONDA_FORGE_CHANNEL=conda-forge
ENV MAMBA_ROOT_PREFIX=/opt/conda PYTHONDONTWRITEBYTECODE=1
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends ca-certificates bzip2 libgomp1 libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY support/common/micromamba-linux-64.tar.bz2 /tmp/micromamba.tar.bz2
RUN tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba && rm /tmp/micromamba.tar.bz2
RUN micromamba create -y -p /opt/conda/envs/meep -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.11 'pymeep=1.29.*' 'numpy=1.26.*' 'scipy=1.13.*' pip && micromamba clean -afy
RUN micromamba create -y -p /opt/conda/envs/openyield -c vlsida-eda -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.9.19 xyce=7.4 suitesparse=5.10.1 trilinos=12.18.1 boost-cpp=1.70.0 fftw=3.3.10 numpy=1.26.4 scipy=1.13.1 pyyaml=6.0.2 pyspice=1.5 pip && micromamba clean -afy
RUN micromamba create -y -p /opt/conda/envs/calculix -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.12 calculix numpy scipy pandas && micromamba clean -afy && rm -f /usr/local/bin/micromamba
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/meep/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" 'numpy<2' 'opencv-python-headless<4.11' && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/meep/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" --no-deps imageruler==0.3.0 && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/openyield/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" pandas==2.2.3 skidl==2.0.1 && ln -sf /opt/conda/envs/calculix/bin/ccx /opt/conda/envs/calculix/bin/ccx_2.21
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN /opt/conda/envs/meep/bin/python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && /opt/conda/envs/meep/bin/python /opt/db_tasks/D816/bench/precompute_ref.py && rm /tmp/prepare_task_payloads.py && chmod -R a+rX /opt/conda && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

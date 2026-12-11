FROM python:3.11-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends curl bzip2 ca-certificates git openbabel libopenbabel7 libgomp1 libxrender1 libxext6 libexpat1 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba && micromamba create -y -p /opt/chem -c conda-forge xtb=6.8.0 openbabel=3.2.1 && micromamba clean -a -y && rm /usr/local/bin/micromamba
RUN python -m venv /opt/venvs/rd24 && /opt/venvs/rd24/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 rdkit==2024.9.6 && git clone https://github.com/dockstring/dockstring.git /tmp/dockstring && git -C /tmp/dockstring checkout b5398322da8864fc6ac54061582db0850483a309 && /opt/venvs/rd24/bin/pip install --no-cache-dir --no-deps /tmp/dockstring && find /opt/venvs/rd24 -type f -name vina_linux -exec chmod 755 {} + && test "$(find /opt/venvs/rd24 -type f -name vina_linux | wc -l)" -eq 1 && rm -rf /tmp/dockstring
RUN python -m venv /opt/venvs/rd25 && /opt/venvs/rd25/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 rdkit==2025.9.1 feos==0.8.0 si-units==0.10.0
COPY tasks/ /opt/db_tasks/
RUN chmod 755 /opt/db_tasks/D514/bench/qvina /opt/db_tasks/D515/bench/qvina /opt/db_tasks/D516/bench/qvina
COPY scorer_manifest.json /opt/bench/scorer_manifest.json
COPY ldm_grade.py /opt/bench/ldm_grade.py
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,a-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

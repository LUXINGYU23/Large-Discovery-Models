FROM python:3.11-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates build-essential libgomp1 libexpat1 glpk-utils libglpk-dev && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/rna24 && /opt/venvs/rna24/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.4.6 scipy==1.17.1 ViennaRNA==2.8.0 cobra==0.32.1
RUN python -m venv /opt/venvs/rna22 && /opt/venvs/rna22/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 ViennaRNA==2.6.4 cobra==0.29.1 highspy
RUN python -m venv /opt/venvs/rna_cobra && /opt/venvs/rna_cobra/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 cobra==0.32.1 highspy==1.16.1
RUN mkdir -p /opt/build-revisions && git clone --depth 1 https://github.com/tommyhuangthu/EvoEF2.git /opt/evoef2 && git -C /opt/evoef2 rev-parse HEAD > /opt/build-revisions/EvoEF2 && cd /opt/evoef2 && g++ -O3 --fast-math -o EvoEF2 src/*.cpp && rm -rf .git src example EvoEF2.exe
RUN git clone --depth 1 https://github.com/LinearFold/LinearFold.git /tmp/LinearFold && git -C /tmp/LinearFold rev-parse HEAD > /opt/build-revisions/LinearFold && make -C /tmp/LinearFold -j2 && install -m 755 /tmp/LinearFold/bin/linearfold_v /usr/local/bin/linearfold_v && rm -rf /tmp/LinearFold
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json /opt/bench/scorer_manifest.json
COPY ldm_grade.py /opt/bench/ldm_grade.py
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,a-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

FROM python:3.11-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libexpat1 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/np126 && /opt/venvs/np126/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 qutip==5.0.4 pandapower==2.14.11
COPY support/D049/wheels/ /tmp/wheels/
RUN cd /tmp/wheels && sha256sum -c SHA256SUMS && python -m venv /opt/venvs/np123 && /opt/venvs/np123/bin/pip install --no-index --no-deps /tmp/wheels/numpy*.whl && rm -rf /tmp/wheels
COPY support/D533/requirements.txt /tmp/andes-requirements.txt
RUN python -m venv /opt/venvs/andes && /opt/venvs/andes/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" -r /tmp/andes-requirements.txt && /opt/venvs/andes/bin/andes prepare -q && rm /tmp/andes-requirements.txt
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

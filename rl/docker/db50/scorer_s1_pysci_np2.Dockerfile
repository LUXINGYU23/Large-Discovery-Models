FROM python:3.11-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends openems ngspice libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/np22 && /opt/venvs/np22/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 xarray==2025.1.2 capytaine==2.2.1 fcmaes==2.2.0 mujoco==3.3.7
RUN python -m venv /opt/venvs/np24_fc && /opt/venvs/np24_fc/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.4.6 scipy==1.15.2 fcmaes==2.2.0
RUN python -m venv /opt/venvs/np24_pybamm && /opt/venvs/np24_pybamm/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.4.6 scipy==1.17.1 pybamm==26.11.0.1
COPY tasks/ /opt/db_tasks/
RUN chmod 755 /opt/db_tasks/D916/bench/checker
COPY scorer_manifest.json /opt/bench/scorer_manifest.json
COPY ldm_grade.py /opt/bench/ldm_grade.py
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,a-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

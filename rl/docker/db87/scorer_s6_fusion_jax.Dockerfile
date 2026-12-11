FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends libgomp1 libopenmpi3 libglib2.0-0 libxcb1 libgl1 build-essential cmake ninja-build libnetcdf-dev libhdf5-dev libopenblas0 liblapack3 libgfortran5 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/simsopt && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/simsopt/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 simsopt==1.11.1
RUN python -m venv /opt/venvs/vmec && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/vmec/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" constellaration==0.4.0 vmecpp==0.5.4 booz_xform==0.0.9
RUN python -m venv /opt/venvs/invrs && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/invrs/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" invrs-gym==1.6.2 fmmax==1.7.1 imageruler==0.3.0 ceviche==0.1.3 ceviche-challenges==1.0.2 agjax==0.3.7 totypes==0.9.1 jax==0.10.2 jaxlib==0.10.2 numpy==2.2.6 scipy==1.15.3
COPY support/D684/ /tmp/ri2-support/
RUN RI2_DIR=/opt/venvs/invrs/lib/python3.11/site-packages/refractiveindex2/database/ddaffcc15c488a1e17846c239b28f04b63202097 \
    && mkdir -p "$RI2_DIR" \
    && if [ -f /tmp/ri2-support/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip ]; then \
         cp /tmp/ri2-support/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip "$RI2_DIR/"; \
       fi \
    && rm -rf /tmp/ri2-support \
    && /opt/venvs/invrs/bin/python -c "import invrs_gym, fmmax, imageruler, ceviche_challenges, jax; print('invrs-gym verifier OK', jax.__version__)" \
    && chmod -R a+rX /opt/venvs/invrs
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json /opt/bench/scorer_manifest.json
COPY ldm_grade.py /opt/bench/ldm_grade.py
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

FROM python:3.11-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends unzip libgomp1 libgfortran5 liblapack3 libblas3 gfortran gcc g++ make cmake git ca-certificates libx11-dev && rm -rf /var/lib/apt/lists/*
COPY support/D517/SU2_v8.6.0_linux64-omp.zip /tmp/su2.zip
RUN mkdir -p /opt/su2 && unzip -q /tmp/su2.zip -d /opt/su2 && rm /tmp/su2.zip && chmod -R a+rx /opt/su2/bin
RUN mkdir -p /opt/build-revisions && git clone https://github.com/RobotLocomotion/xfoil.git /tmp/xfoil && git -C /tmp/xfoil rev-parse HEAD > /opt/build-revisions/XFoil && cmake -S /tmp/xfoil -B /tmp/xfoil/build -DCMAKE_Fortran_FLAGS='-O2 -fallow-argument-mismatch' -DCMAKE_C_FLAGS='-O2' && cmake --build /tmp/xfoil/build --target xfoil -j4 && install -m 755 /tmp/xfoil/build/src/xfoil /usr/local/bin/xfoil && rm -rf /tmp/xfoil
RUN python -m venv /opt/venvs/aero && /opt/venvs/aero/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 openseespy==3.7.1.2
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

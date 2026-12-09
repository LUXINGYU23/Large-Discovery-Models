ARG BASE_IMAGE=sha256:8fbbd61cd8789e63c1cf15d0b4499dba9fb148cf7619a919c2bfa768744bc935

FROM ${BASE_IMAGE}

COPY ldm_grade.py /opt/bench/ldm_grade.py

RUN chmod 0555 /opt/bench/ldm_grade.py \
    && chmod a+rX /opt/bench \
    && test -x /opt/mm/bin/python3 \
    && command -v tar >/dev/null \
    && command -v gzip >/dev/null \
    && command -v base64 >/dev/null \
    && /opt/mm/bin/python3 -c "import py_compile; py_compile.compile('/opt/bench/ldm_grade.py', cfile='/tmp/ldm_grade.pyc', doraise=True)" \
    && rm -f /tmp/ldm_grade.pyc

ENV OPENMM_CPU_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    AMBERHOME=/opt/mm

WORKDIR /workspace
CMD ["sleep", "infinity"]

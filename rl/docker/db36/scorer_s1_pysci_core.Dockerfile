FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG CONDA_FORGE_CHANNEL=conda-forge
ARG UV_PYTHON_INSTALL_MIRROR=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential bzip2 ca-certificates cmake g++ gcc gfortran glpk-utils \
        libblas3 libboost-math-dev libboost-serialization-dev libexpat1 \
        libgfortran5 libgl1 libglib2.0-0 libglpk-dev libgomp1 libhdf5-serial-dev \
        liblapack3 libnetcdf-dev libopenbabel7 libopenblas-dev libx11-dev \
        libxext6 libxml2-dev libxrender1 libxslt1-dev make netcdf-bin \
        ninja-build openbabel pkg-config swig unzip \
    && rm -rf /var/lib/apt/lists/*

# Standalone Python 3.12 alongside base Python 3.11 for py312 tasks (D525, D526, D560, D858).
RUN --mount=type=cache,target=/root/.cache/pip set -eu; \
    PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install -i "$UV_INDEX_URL" uv; \
    export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8 UV_PYTHON_INSTALL_DIR=/opt/python312; \
    if [ -n "${UV_PYTHON_INSTALL_MIRROR}" ]; then export UV_PYTHON_INSTALL_MIRROR; else unset UV_PYTHON_INSTALL_MIRROR; fi; \
    uv python install 3.12; \
    PY312="$(find /opt/python312 -maxdepth 3 -path '*/bin/python3.12' | head -n 1)"; \
    test -x "$PY312"; \
    ln -sf "$PY312" /usr/local/bin/python3.12; \
    uv venv --python "$PY312" --seed /opt/venvs/rna312; \
    uv venv --python "$PY312" --seed /opt/venvs/epanet; \
    uv venv --python "$PY312" --seed /opt/venvs/amici; \
    /opt/venvs/rna312/bin/python --version | grep -q '^Python 3\.12\.'; \
    pip uninstall -y uv; \
    rm -rf /root/.cache/uv; \
    chmod -R a+rX /opt/python312

# Shared conda chemistry binaries (/opt/chem -> /opt/xtb for D669, D790, D814).
COPY support/common/micromamba-linux-64.tar.bz2 /tmp/micromamba.tar.bz2
RUN tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba \
    && rm /tmp/micromamba.tar.bz2 \
    && micromamba create -y -p /opt/chem -c "$CONDA_FORGE_CHANNEL" --override-channels xtb=6.8.0 openbabel=3.2.1 \
    && micromamba clean -afy \
    && rm -f /usr/local/bin/micromamba \
    && ln -s /opt/chem /opt/xtb

# Pre-compiled SU2 v8.6.0 from pinned D689 verifier archive.
COPY support/D689/SU2_v8.6.0_linux64-omp.zip /tmp/su2.zip
RUN mkdir -p /opt/build-revisions /opt/su2 \
    && unzip -q /tmp/su2.zip -d /opt/su2 && chmod -R a+rx /opt/su2/bin \
    && rm -f /tmp/su2.zip

# Shared Python 3.11 numeric venvs (D562/D689/D853/D903/D910/D916/D934 -> np22; D766 -> np24_pybamm; D561 -> pystorms).
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/np22 \
    && python -m venv /opt/venvs/np24_pybamm \
    && python -m venv /opt/venvs/pystorms \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np22/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np24_pybamm/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.4.6 scipy==1.17.1 pybamm==26.11.0.1

COPY support/D561/wheels/ /tmp/wheels561/
COPY support/D561/linux-pins.txt support/D561/linux-wheel-sha256.txt /tmp/
RUN cd /tmp/wheels561 && sha256sum -c /tmp/linux-wheel-sha256.txt \
    && /opt/venvs/pystorms/bin/pip install --no-cache-dir --no-index --find-links=/tmp/wheels561 -r /tmp/linux-pins.txt julian==0.14 pystorms==2.0.0 \
    && rm -rf /tmp/wheels561 /tmp/linux-pins.txt /tmp/linux-wheel-sha256.txt

# RNA, metabolic, and docking venvs (D305/D767 -> rna24; D713 -> rna_cobra; D791/D792 -> rd24 + dockstring).
COPY support/common/dockstring.tar.gz /tmp/dockstring.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/rna24 \
    && python -m venv /opt/venvs/rna_cobra \
    && python -m venv /opt/venvs/rd24 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna24/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.4.6 scipy==1.17.1 ViennaRNA==2.8.0 cobra==0.32.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna_cobra/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 cobra==0.32.1 highspy==1.16.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rd24/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 rdkit==2024.9.6 \
    && mkdir -p /tmp/dockstring && tar -xzf /tmp/dockstring.tar.gz -C /tmp/dockstring --strip-components=1 \
    && printf 'b5398322da8864fc6ac54061582db0850483a309\n' > /opt/build-revisions/dockstring \
    && printf 'graft dockstring/resources\n' > /tmp/dockstring/MANIFEST.in \
    && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_DOCKSTRING=0.3.2 VCS_VERSIONING_PRETEND_VERSION_FOR_DOCKSTRING=0.3.2 PIP_INDEX_URL="$UV_INDEX_URL" /opt/venvs/rd24/bin/pip install --no-deps /tmp/dockstring \
    && find /opt/venvs/rd24 -type f -name vina_linux -exec chmod 755 {} + \
    && test "$(find /opt/venvs/rd24 -type f -name vina_linux | wc -l)" -eq 1 \
    && rm -rf /tmp/dockstring /tmp/dockstring.tar.gz

# Extended scientific & DFT venvs (D854 -> neuron; D861 -> xsuite; D669 -> pyscf28; D814 -> pyscf215; D790 -> tartarus).
COPY support/D790/polanyi.tar.gz /tmp/polanyi.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/neuron \
    && python -m venv /opt/venvs/xsuite \
    && python -m venv /opt/venvs/pyscf28 \
    && python -m venv /opt/venvs/pyscf215 \
    && python -m venv /opt/venvs/tartarus \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/neuron/bin/pip install -i "$UV_INDEX_URL" \
        neuron==8.2.6 efel==5.7.34 bluepyopt==1.14.28 numpy==1.26.4 scipy==1.13.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/xsuite/bin/pip install -i "$UV_INDEX_URL" \
        xsuite numpy scipy \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/pyscf28/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.8.0 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/pyscf215/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.15.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/tartarus/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 rdkit==2024.9.6 pyscf==2.8.0 morfeus-ml geodesic-interpolate pyberny geometric loguru xtb wurlitzer scikit-learn typing_extensions \
    && mkdir -p /tmp/polanyi && tar -xzf /tmp/polanyi.tar.gz -C /tmp/polanyi --strip-components=1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/tartarus/bin/pip install --no-cache-dir --no-deps -i "$UV_INDEX_URL" /tmp/polanyi \
    && rm -rf /tmp/polanyi /tmp/polanyi.tar.gz

# Python 3.12 venvs (D525/D526 -> rna312; D858 -> amici + Raimundez_PCB2020).
COPY support/D525/requirements.txt /tmp/d525-requirements.txt
COPY support/D526/requirements.txt /tmp/d526-requirements.txt
COPY support/D858/petab-benchmark-problems.tar.gz /tmp/petab.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip cmp -s /tmp/d525-requirements.txt /tmp/d526-requirements.txt \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna312/bin/pip install -i "$UV_INDEX_URL" --no-deps --only-binary=:all: --require-hashes -r /tmp/d525-requirements.txt \
    && rm -f /tmp/d525-requirements.txt /tmp/d526-requirements.txt \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/pip install -i "$UV_INDEX_URL" petab==0.10.0 amici==1.2.0 \
    && mkdir -p /opt/petab_bench && tar -xzf /tmp/petab.tar.gz -C /opt/petab_bench --strip-components=1 && rm /tmp/petab.tar.gz \
    && AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/python -c "import petab.v1 as petab, amici.importers.petab.v1 as ap; p=petab.Problem.from_yaml('/opt/petab_bench/Benchmark-Models/Raimundez_PCB2020/Raimundez_PCB2020.yaml'); ap.import_petab_problem(p, output_dir='/opt/amici_raimundez', model_name='Raimundez_PCB2020', generate_sensitivity_code=False, verbose=False)"

# Geo/C/Fortran runtimes and D861 FCC-ee optics data (D859, D860, D861, D864).
COPY support/D859/ /tmp/assets/D859/
COPY support/D860/src/ /tmp/d860-src/
COPY support/D861/fccee_xsuite_tuning.tar.gz /tmp/assets/D861/fccee_xsuite_tuning.tar.gz
COPY support/D864/ /tmp/assets/D864/
RUN --mount=type=cache,target=/root/.cache/pip PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install -i "$UV_INDEX_URL" numpy==2.2.6 scipy==1.15.3 \
    && mkdir -p /opt/raven_src /opt/bmsc /opt/cardamom /opt/fccee \
    && tar -xzf /tmp/assets/D859/RavenHydroFramework.tar.gz -C /opt/raven_src --strip-components=1 \
    && sed -i 's/PROJECT(Raven CXX)/PROJECT(Raven C CXX)/' /opt/raven_src/CMakeLists.txt \
    && mkdir /opt/raven_src/build && cd /opt/raven_src/build && cmake .. && make -j8 \
    && tar -xzf /tmp/assets/D859/BMSC.tar.gz -C /opt/bmsc --strip-components=1 \
    && rm -rf /opt/bmsc/figures /opt/bmsc/setup_with_results/parameters.zip /opt/bmsc/setup_with_results/results.zip \
    && tar -xzf /tmp/assets/D861/fccee_xsuite_tuning.tar.gz -C /opt/fccee --strip-components=1 \
    && tar -xzf /tmp/assets/D864/CARDAMOM_v2.3.tar.gz -C /opt/cardamom --strip-components=1 \
    && gcc -O2 /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.c -o /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.exe -lm -lnetcdf \
    && cd /tmp/d860-src/mf2005/make && make mf2005 SYSLIBS='-lc -static' \
    && mkdir -p /tmp/d860-bin && cp mf2005 /tmp/d860-bin/ \
    && cd /tmp/d860-src/mt3dms \
    && for f in mt_utl5.for mt_fmi5.for mt_btn5.for mt_adv5.for mt_dsp5.for mt_ssm5.for mt_rct5.for mt_gcg5.for mt_tob5.for mt_hss5.for mt3dms5.for; do gfortran -O2 -std=legacy -ffixed-line-length-132 -c "$f" || exit 1; done \
    && gfortran -O2 -static -o /tmp/d860-bin/mt3dms *.o \
    && cd /tmp/d860-src/objfunc3 && gfortran -O2 -std=legacy -static -o /tmp/d860-bin/objfunc3 objfunc3.for \
    && rm -rf /tmp/d860-src /tmp/assets

COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py

RUN chmod 755 /opt/db_tasks/D916/bench/checker /opt/db_tasks/D560/bench/libepanet2.so \
    && mkdir -p /opt/db_tasks/D860/bench/bin && cp /tmp/d860-bin/* /opt/db_tasks/D860/bench/bin/ && rm -rf /tmp/d860-bin \
    && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && cd /opt/db_tasks/D854/bench/l5pc && /opt/venvs/neuron/bin/nrnivmodl mechanisms

RUN --mount=type=bind,source=support/D561/calibration,target=/tmp/d561_refs,readonly \
    cp -a /opt/db_tasks/D561/bench /tmp/d561_cal \
    && cp /tmp/d561_refs/baseline.json /tmp/d561_refs/reference.json /tmp/d561_cal/ \
    && /opt/venvs/pystorms/bin/python /tmp/d561_cal/calibrate.py \
    && cp /tmp/d561_cal/calibration.json /opt/db_tasks/D561/bench/ \
    && rm -rf /tmp/d561_cal \
    && rm -f /tmp/prepare_task_payloads.py \
    && chmod -R a+rX /opt/venvs /opt/python312 /opt/chem /opt/su2 /opt/fccee /opt/raven_src /opt/bmsc /opt/cardamom /opt/petab_bench /opt/amici_raimundez /opt/build-revisions \
    && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench \
    && chmod 555 /opt/db_tasks/D916/bench/checker

WORKDIR /tmp
CMD ["sleep", "infinity"]

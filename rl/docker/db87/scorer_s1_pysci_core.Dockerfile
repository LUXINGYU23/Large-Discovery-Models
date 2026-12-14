FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG CONDA_FORGE_CHANNEL=conda-forge
ARG UV_PYTHON_INSTALL_MIRROR=""
ARG PYTORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    COBAYA_PACKAGES=/opt/cobaya_packages \
    SAGADIR=/opt/saga \
    HOSTTYPE=x86_64 \
    FORTRAN=gfortran

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential bzip2 ca-certificates cmake g++ gcc gfortran glpk-utils \
        libblas3 libboost-math-dev libboost-serialization-dev libexpat1 \
        libgfortran5 libgl1 libglib2.0-0 libglpk-dev libgomp1 libhdf5-serial-dev \
        liblapack3 libnetcdf-dev libopenbabel7 libopenblas-dev libx11-dev \
        libxext6 libxml2-dev libxrender1 libxslt1-dev make netcdf-bin ngspice \
        ninja-build openbabel openems pkg-config swig unzip \
    && rm -rf /var/lib/apt/lists/*

# Install standalone Python 3.12 alongside base Python 3.11 for py312 tasks (D525, D526, D560, D858, deeplens).
RUN --mount=type=cache,target=/root/.cache/pip set -eu; \
    PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install -i "$UV_INDEX_URL" uv; \
    export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8 UV_PYTHON_INSTALL_DIR=/opt/python312; \
    if [ -n "$UV_PYTHON_INSTALL_MIRROR" ]; then export UV_PYTHON_INSTALL_MIRROR; else unset UV_PYTHON_INSTALL_MIRROR; fi; \
    uv python install 3.12; \
    PY312="$(find /opt/python312 -maxdepth 3 -path '*/bin/python3.12' | head -n 1)"; \
    test -x "$PY312"; \
    ln -sf "$PY312" /usr/local/bin/python3.12; \
    uv venv --python "$PY312" --seed /opt/venvs/deeplens; \
    uv venv --python "$PY312" --seed /opt/venvs/rna312; \
    uv venv --python "$PY312" --seed /opt/venvs/epanet; \
    uv venv --python "$PY312" --seed /opt/venvs/amici; \
    /opt/venvs/deeplens/bin/python --version | grep -q '^Python 3\.12\.'; \
    pip uninstall -y uv; \
    rm -rf /root/.cache/uv; \
    chmod -R a+rX /opt/python312

# Shared conda chemistry binaries (/opt/chem -> /opt/xtb symlink covers both D512..D516 and D660/D669/D790/D814).
COPY support/common/micromamba-linux-64.tar.bz2 /tmp/micromamba.tar.bz2
RUN tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba \
    && rm /tmp/micromamba.tar.bz2 \
    && micromamba create -y -p /opt/chem -c "$CONDA_FORGE_CHANNEL" --override-channels xtb=6.8.0 openbabel=3.2.1 \
    && micromamba clean -afy \
    && rm -f /usr/local/bin/micromamba \
    && ln -s /opt/chem /opt/xtb

# Pre-compiled native scientific tools from pinned offline support archives.
COPY support/common/EvoEF2.tar.gz support/common/LinearFold.tar.gz support/common/xfoil.tar.gz /tmp/src_tools/
COPY support/D517/SU2_v8.6.0_linux64-omp.zip /tmp/su2.zip
RUN mkdir -p /opt/build-revisions /opt/evoef2 /tmp/LinearFold /tmp/xfoil /opt/su2 \
    && tar -xzf /tmp/src_tools/EvoEF2.tar.gz -C /opt/evoef2 --strip-components=1 \
    && printf '38df01d305ed728ef067c3e0d22072058f33e255\n' > /opt/build-revisions/EvoEF2 \
    && cd /opt/evoef2 && g++ -O3 --fast-math -o EvoEF2 src/*.cpp && rm -rf src example EvoEF2.exe \
    && tar -xzf /tmp/src_tools/LinearFold.tar.gz -C /tmp/LinearFold --strip-components=1 \
    && printf 'c3ee9bd80c06c2fc39a7bb7ae5e77b9566227cac\n' > /opt/build-revisions/LinearFold \
    && make -C /tmp/LinearFold -j4 && install -m 755 /tmp/LinearFold/bin/linearfold_v /usr/local/bin/linearfold_v \
    && tar -xzf /tmp/src_tools/xfoil.tar.gz -C /tmp/xfoil --strip-components=1 \
    && printf 'd11a1544b53623c01bb3b0cceb5862311be0e1f8\n' > /opt/build-revisions/XFoil \
    && cmake -S /tmp/xfoil -B /tmp/xfoil/build -DCMAKE_Fortran_FLAGS='-O2 -fallow-argument-mismatch' -DCMAKE_C_FLAGS='-O2' \
    && cmake --build /tmp/xfoil/build --target xfoil -j4 \
    && install -m 755 /tmp/xfoil/build/src/xfoil /usr/local/bin/xfoil \
    && unzip -q /tmp/su2.zip -d /opt/su2 && chmod -R a+rx /opt/su2/bin \
    && rm -rf /tmp/src_tools /tmp/LinearFold /tmp/xfoil /tmp/su2.zip

# Shared Python 3.11 numeric venvs (deduplicated np22, np123, np126 across former s1/s2/s8).
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/np22 \
    && python -m venv /opt/venvs/np24_fc \
    && python -m venv /opt/venvs/np24_pybamm \
    && python -m venv /opt/venvs/np123 \
    && python -m venv /opt/venvs/np126 \
    && python -m venv /opt/venvs/andes \
    && python -m venv /opt/venvs/pystorms \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np22/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 xarray==2025.1.2 capytaine==2.2.1 fcmaes==2.2.0 mujoco==3.3.7 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np24_fc/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.4.6 scipy==1.15.2 fcmaes==2.2.0 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np24_pybamm/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.4.6 scipy==1.17.1 pybamm==26.11.0.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/np126/bin/pip install -i "$UV_INDEX_URL" \
        numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 qutip==5.0.4 pandapower==2.14.11 numba h5py

COPY support/D049/wheels/ /tmp/wheels049/
COPY support/D018/wheels/ /tmp/wheels018/
COPY support/D294/wheels/ /tmp/wheels294/
COPY support/D561/wheels/ /tmp/wheels561/
COPY support/D561/linux-pins.txt support/D561/linux-wheel-sha256.txt /tmp/
COPY support/D533/requirements.txt /tmp/andes-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip cd /tmp/wheels049 && sha256sum -c SHA256SUMS \
    && cd /tmp/wheels018 && sha256sum -c SHA256SUMS \
    && cd /tmp/wheels294 && sha256sum -c SHA256SUMS \
    && /opt/venvs/np123/bin/pip install --no-cache-dir --no-index --find-links=/tmp/wheels018 numpy==1.23.5 scipy==1.10.1 \
    && cd /tmp/wheels561 && sha256sum -c /tmp/linux-wheel-sha256.txt \
    && /opt/venvs/pystorms/bin/pip install --no-cache-dir --no-index --find-links=/tmp/wheels561 -r /tmp/linux-pins.txt julian==0.14 pystorms==2.0.0 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/andes/bin/pip install -i "$UV_INDEX_URL" -r /tmp/andes-requirements.txt \
    && /opt/venvs/andes/bin/andes prepare -q \
    && rm -rf /tmp/wheels049 /tmp/wheels018 /tmp/wheels294 /tmp/wheels561 /tmp/linux-pins.txt /tmp/linux-wheel-sha256.txt /tmp/andes-requirements.txt

# RNA, chemistry, and aero venvs (former s3, s4, s5).
COPY support/common/dockstring.tar.gz /tmp/dockstring.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/rna24 \
    && python -m venv /opt/venvs/rna22 \
    && python -m venv /opt/venvs/rna_cobra \
    && python -m venv /opt/venvs/rd24 \
    && python -m venv /opt/venvs/rd25 \
    && python -m venv /opt/venvs/aero \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna24/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.4.6 scipy==1.17.1 ViennaRNA==2.8.0 cobra==0.32.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna22/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 ViennaRNA==2.6.4 cobra==0.29.1 highspy \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna_cobra/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 cobra==0.32.1 highspy==1.16.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rd24/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 rdkit==2024.9.6 \
    && mkdir -p /tmp/dockstring && tar -xzf /tmp/dockstring.tar.gz -C /tmp/dockstring --strip-components=1 \
    && printf 'graft dockstring/resources\n' > /tmp/dockstring/MANIFEST.in \
    && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_DOCKSTRING=0.3.2 VCS_VERSIONING_PRETEND_VERSION_FOR_DOCKSTRING=0.3.2 PIP_INDEX_URL="$UV_INDEX_URL" /opt/venvs/rd24/bin/pip install --no-deps /tmp/dockstring \
    && find /opt/venvs/rd24 -type f -name vina_linux -exec chmod 755 {} + \
    && test "$(find /opt/venvs/rd24 -type f -name vina_linux | wc -l)" -eq 1 \
    && rm -rf /tmp/dockstring /tmp/dockstring.tar.gz \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rd25/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 rdkit==2025.9.1 feos==0.8.0 si-units==0.10.0 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/aero/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 openseespy==3.7.1.2

# Extended scientific & DFT venvs (former s8, s11).
COPY support/D790/polanyi.tar.gz /tmp/polanyi.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/neuron \
    && python -m venv /opt/venvs/calphad \
    && python -m venv /opt/venvs/xsuite \
    && python -m venv /opt/venvs/pyscf28 \
    && python -m venv /opt/venvs/pyscf215 \
    && python -m venv /opt/venvs/tartarus \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/neuron/bin/pip install -i "$UV_INDEX_URL" \
        neuron==8.2.6 efel==5.7.34 bluepyopt==1.14.28 numpy==1.26.4 scipy==1.13.1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/calphad/bin/pip install -i "$UV_INDEX_URL" \
        pycalphad==0.12.0 espei numpy scipy \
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

# Python 3.12 venvs (former s7, s10: deeplens, shared rna312, epanet, amici).
COPY support/common/DeepLens.tar.gz /tmp/DeepLens.tar.gz
COPY support/D525/requirements.txt /tmp/d525-requirements.txt
COPY support/D526/requirements.txt /tmp/d526-requirements.txt
COPY support/D858/petab-benchmark-problems.tar.gz /tmp/petab.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip cmp -s /tmp/d525-requirements.txt /tmp/d526-requirements.txt \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna312/bin/pip install -i "$UV_INDEX_URL" --no-deps --only-binary=:all: --require-hashes -r /tmp/d525-requirements.txt \
    && rm -f /tmp/d525-requirements.txt /tmp/d526-requirements.txt \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/deeplens/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.5.4 scipy==1.18.1 matplotlib==3.11.2 opencv-python-headless==5.1.0.95 scikit-image==0.26.0 \
        einops==0.8.2 tqdm==4.70.1 PyYAML==6.0.4 networkx sympy fsspec jinja2 filelock typing-extensions \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/deeplens/bin/pip install \
        --index-url "$PYTORCH_CPU_INDEX" --extra-index-url "$UV_INDEX_URL" \
        torch==2.15.0+cpu torchvision==0.29.2+cpu \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/deeplens/bin/pip install -i "$UV_INDEX_URL" lpips==0.1.4 \
    && mkdir -p /tmp/DeepLens && tar -xzf /tmp/DeepLens.tar.gz -C /tmp/DeepLens --strip-components=1 \
    && printf 'graft deeplens/material\n' >> /tmp/DeepLens/MANIFEST.in \
    && PIP_INDEX_URL="$UV_INDEX_URL" /opt/venvs/deeplens/bin/pip install --no-deps /tmp/DeepLens \
    && test -f /opt/venvs/deeplens/lib/python3.12/site-packages/deeplens/material/materials_data.json \
    && rm -rf /tmp/DeepLens /tmp/DeepLens.tar.gz \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/pip install -i "$UV_INDEX_URL" petab==0.10.0 amici==1.2.0 \
    && mkdir -p /opt/petab_bench && tar -xzf /tmp/petab.tar.gz -C /opt/petab_bench --strip-components=1 && rm /tmp/petab.tar.gz \
    && AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/python -c "import petab.v1 as petab, amici.importers.petab.v1 as ap; p=petab.Problem.from_yaml('/opt/petab_bench/Benchmark-Models/Raimundez_PCB2020/Raimundez_PCB2020.yaml'); ap.import_petab_problem(p, output_dir='/opt/amici_raimundez', model_name='Raimundez_PCB2020', generate_sensitivity_code=False, verbose=False)"

# Geo/C/Fortran runtimes (former s9).
COPY support/D857/ /tmp/assets/D857/
COPY support/D859/ /tmp/assets/D859/
COPY support/D860/src/ /tmp/d860-src/
COPY support/D863/ /tmp/assets/D863/
COPY support/D864/ /tmp/assets/D864/
COPY support/D866/ /tmp/assets/D866/
RUN --mount=type=cache,target=/root/.cache/pip PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install -i "$UV_INDEX_URL" numpy==2.2.6 scipy camb==2.0.5 cobaya==3.6.2 \
    && mkdir -p /tmp/clipy /opt/cobaya_packages/data/planck_2018 /opt/cobaya_packages/data/planck_supp_data_and_covmats \
    && tar -xzf /tmp/assets/D857/clipy.tar.gz -C /tmp/clipy --strip-components=1 \
    && PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install -i "$UV_INDEX_URL" /tmp/clipy \
    && tar -xzf /tmp/assets/D857/COM_Likelihood_Data-baseline_R3.00.tar.gz -C /opt/cobaya_packages/data/planck_2018 \
    && tar -xzf /tmp/assets/D857/planck_supp_data_and_covmats.tar.gz -C /opt/cobaya_packages/data/planck_supp_data_and_covmats --strip-components=1 \
    && rm -rf /tmp/clipy \
    && mkdir -p /opt/raven_src /opt/bmsc \
    && tar -xzf /tmp/assets/D859/RavenHydroFramework.tar.gz -C /opt/raven_src --strip-components=1 \
    && sed -i 's/PROJECT(Raven CXX)/PROJECT(Raven C CXX)/' /opt/raven_src/CMakeLists.txt \
    && mkdir /opt/raven_src/build && cd /opt/raven_src/build && cmake .. && make -j8 \
    && tar -xzf /tmp/assets/D859/BMSC.tar.gz -C /opt/bmsc --strip-components=1 \
    && rm -rf /opt/bmsc/figures /opt/bmsc/setup_with_results/parameters.zip /opt/bmsc/setup_with_results/results.zip \
    && mkdir -p /opt/saga /opt/cardamom /opt/dssat-csm-os /opt/wheat_bench \
    && tar -xzf /tmp/assets/D863/saga5.5.tar.gz -C /opt/saga --strip-components=1 \
    && tar -xzf /tmp/assets/D864/CARDAMOM_v2.3.tar.gz -C /opt/cardamom --strip-components=1 \
    && tar -xzf /tmp/assets/D866/dssat-csm-os.tar.gz -C /opt/dssat-csm-os --strip-components=1 \
    && tar -xzf /tmp/assets/D866/wheat_bench.tar.gz -C /opt/wheat_bench --strip-components=1 \
    && gcc -O2 /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.c -o /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.exe -lm -lnetcdf \
    && mkdir /opt/dssat-csm-os/build && cd /opt/dssat-csm-os/build \
    && cmake -DCMAKE_BUILD_TYPE=RELEASE -DCMAKE_Fortran_COMPILER=gfortran -DCMAKE_INSTALL_PREFIX=/opt/dssat48 .. \
    && make -j8 && make install \
    && mkdir -p /opt/dssat48/Soil /opt/dssat48/Weather \
    && cp -r /opt/wheat_bench/data/DSSAT48/Soil/* /opt/dssat48/Soil/ \
    && cp -r /opt/wheat_bench/data/DSSAT48/Weather/* /opt/dssat48/Weather/ \
    && rm -rf /opt/dssat-csm-os /opt/wheat_bench/output \
    && printf '#!/bin/sh\nexec /usr/bin/gfortran -std=legacy -fallow-argument-mismatch "$@"\n' > /usr/local/bin/gfortran \
    && chmod +x /usr/local/bin/gfortran \
    && find /opt/saga \( -name '*.mod' -o -name '*.o' \) -delete \
    && cd /opt/saga/src && make objdir && make library snap && rm /usr/local/bin/gfortran \
    && cd /tmp/d860-src/mf2005/make && make mf2005 SYSLIBS='-lc -static' \
    && mkdir -p /tmp/d860-bin && cp mf2005 /tmp/d860-bin/ \
    && cd /tmp/d860-src/mt3dms \
    && for f in mt_utl5.for mt_fmi5.for mt_btn5.for mt_adv5.for mt_dsp5.for mt_ssm5.for mt_rct5.for mt_gcg5.for mt_tob5.for mt_hss5.for mt3dms5.for; do gfortran -O2 -std=legacy -ffixed-line-length-132 -c "$f" || exit 1; done \
    && gfortran -O2 -static -o /tmp/d860-bin/mt3dms *.o \
    && cd /tmp/d860-src/objfunc3 && gfortran -O2 -std=legacy -static -o /tmp/d860-bin/objfunc3 objfunc3.for \
    && rm -rf /tmp/d860-src /tmp/assets

# Former s8 domain datasets and packages.
COPY support/D856/ESPEI.tar.gz support/D861/fccee_xsuite_tuning.tar.gz support/D862/nemesispy.tar.gz support/D862/wasp43b_miri_ktables.tar.gz support/D862/WASP43b_MIRI_Data.zip support/D865/BayesPBPK-tutorial.tar.gz /tmp/s8_assets/
RUN mkdir -p /tmp/espei /opt/fccee /opt/nemesispy /opt/ktables /opt/miri /opt/pbpk /opt/numba_cache \
    && tar -xzf /tmp/s8_assets/ESPEI.tar.gz -C /tmp/espei --strip-components=1 \
    && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ESPEI=0.9.0 VCS_VERSIONING_PRETEND_VERSION_FOR_ESPEI=0.9.0 /opt/venvs/calphad/bin/pip install --no-cache-dir --no-deps --no-build-isolation /tmp/espei \
    && tar -xzf /tmp/s8_assets/fccee_xsuite_tuning.tar.gz -C /opt/fccee --strip-components=1 \
    && tar -xzf /tmp/s8_assets/nemesispy.tar.gz -C /opt/nemesispy --strip-components=1 \
    && tar -xzf /tmp/s8_assets/wasp43b_miri_ktables.tar.gz -C /opt/ktables --strip-components=1 \
    && tar -xzf /tmp/s8_assets/BayesPBPK-tutorial.tar.gz -C /opt/pbpk --strip-components=1 \
    && unzip -j /tmp/s8_assets/WASP43b_MIRI_Data.zip 'WASP43b_MIRI_Data/2_Planetary_Spectra/fiducial_combined.h5' -d /opt/miri \
    && find /opt/nemesispy/nemesispy -name '*.py' -exec sed -i 's/@jit(nopython=True)/@jit(nopython=True, cache=True)/g' {} + \
    && rm -rf /tmp/s8_assets

COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py

RUN chmod 755 /opt/db_tasks/D916/bench/checker \
        /opt/db_tasks/D514/bench/qvina /opt/db_tasks/D515/bench/qvina /opt/db_tasks/D516/bench/qvina \
        /opt/db_tasks/D560/bench/libepanet2.so \
    && mkdir -p /opt/db_tasks/D860/bench/bin && cp /tmp/d860-bin/* /opt/db_tasks/D860/bench/bin/ && rm -rf /tmp/d860-bin \
    && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && mkdir -p /opt/db_tasks/D856/bench/cu_mg_data/input-data \
    && cp /tmp/espei/docs/tutorials/cu-mg-example/Cu-Mg-generated.tdb /tmp/espei/docs/tutorials/cu-mg-example/phase_models.json /opt/db_tasks/D856/bench/cu_mg_data/ \
    && cp -r /tmp/espei/docs/tutorials/cu-mg-example/input-data/zpf /tmp/espei/docs/tutorials/cu-mg-example/input-data/fixed-configuration-thermochemical /opt/db_tasks/D856/bench/cu_mg_data/input-data/ \
    && rm -rf /tmp/espei \
    && cd /opt/db_tasks/D854/bench/l5pc && /opt/venvs/neuron/bin/nrnivmodl mechanisms

RUN --mount=type=bind,source=support/D561/calibration,target=/tmp/d561_refs,readonly \
    cp -a /opt/db_tasks/D561/bench /tmp/d561_cal \
    && cp /tmp/d561_refs/baseline.json /tmp/d561_refs/reference.json /tmp/d561_cal/ \
    && /opt/venvs/pystorms/bin/python /tmp/d561_cal/calibrate.py \
    && cp /tmp/d561_cal/calibration.json /opt/db_tasks/D561/bench/ \
    && rm -rf /tmp/d561_cal

RUN PYTHONPATH=/opt/nemesispy NUMBA_CACHE_DIR=/opt/numba_cache /opt/venvs/np126/bin/python -c \
    "from pathlib import Path; import sys; sys.path.insert(0, '/opt/db_tasks/D862/bench'); import score as sc; b = sc.BENCH; s0 = {k: 0.5 * (b['bounds'][k][0] + b['bounds'][k][1]) for k in b['param_order']}; res = sc.grade({'params': s0}); assert res.get('valid') and res.get('feasible'), res; root = Path('/opt/numba_cache'); nbc = list(root.rglob('*.nbc')); assert nbc, 'D862 warmup did not populate /opt/numba_cache'; print('D862 warmup OK:', len(nbc), 'nbc files')" \
    && rm -f /tmp/prepare_task_payloads.py \
    && chmod -R a+rX /opt/venvs /opt/python312 /opt/chem /opt/evoef2 /opt/su2 /opt/fccee /opt/nemesispy /opt/ktables /opt/miri /opt/pbpk /opt/numba_cache /opt/cobaya_packages /opt/raven_src /opt/bmsc /opt/saga /opt/cardamom /opt/dssat48 /opt/wheat_bench /opt/petab_bench /opt/amici_raimundez /opt/build-revisions \
    && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench

WORKDIR /tmp
CMD ["sleep", "infinity"]

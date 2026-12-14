FROM julia:1.10-bookworm AS julia_base

FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ARG CONDA_FORGE_CHANNEL=conda-forge
ARG JULIA_PKG_SERVER=""
ENV PATH="/usr/local/julia/bin:${PATH}" \
    JULIA_DEPOT_PATH=/opt/julia_depot \
    JULIA_NUM_THREADS=1 \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY --from=julia_base /usr/local/julia /usr/local/julia
RUN ln -sf /usr/local/julia/bin/julia /usr/local/bin/julia \
    && (test -e /usr/bin/python3 || ln -s /usr/local/bin/python3 /usr/bin/python3)

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential bzip2 ca-certificates cmake git libgfortran5 libgl1 \
        libglib2.0-0 libgomp1 libhdf5-dev liblapack3 libnetcdf-dev \
        libopenblas0 libopenmpi3 libxcb1 ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Former s6_fusion_jax venvs (simsopt, vmec, invrs + D684 refractiveindex2 database).
RUN --mount=type=cache,target=/root/.cache/pip python -m venv /opt/venvs/simsopt \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/simsopt/bin/pip install -i "$UV_INDEX_URL" \
        numpy==2.2.6 scipy==1.15.3 simsopt==1.11.1 \
    && python -m venv /opt/venvs/vmec \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/vmec/bin/pip install -i "$UV_INDEX_URL" \
        constellaration==0.4.0 vmecpp==0.5.4 booz_xform==0.0.9 \
    && python -m venv /opt/venvs/invrs \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/invrs/bin/pip install -i "$UV_INDEX_URL" \
        invrs-gym==1.6.2 fmmax==1.7.1 imageruler==0.3.0 ceviche==0.1.3 ceviche-challenges==1.0.2 agjax==0.3.7 totypes==0.9.1 jax==0.10.2 jaxlib==0.10.2 numpy==2.2.6 scipy==1.15.3

COPY support/D684/ /tmp/ri2-support/
RUN RI2_DIR=/opt/venvs/invrs/lib/python3.11/site-packages/refractiveindex2/database/ddaffcc15c488a1e17846c239b28f04b63202097 \
    && mkdir -p "$RI2_DIR" \
    && if [ -f /tmp/ri2-support/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip ]; then \
         cp /tmp/ri2-support/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip "$RI2_DIR/"; \
       fi \
    && rm -rf /tmp/ri2-support \
    && /opt/venvs/invrs/bin/python -c "import invrs_gym, fmmax, imageruler, ceviche_challenges, jax; print('invrs-gym verifier OK', jax.__version__)"

# Former s12_julia environments (PSASimulator.jl + PowerModels/Ipopt/JuMP/JSON).
COPY support/D772/PSASimulator.jl.tar.gz /tmp/psa.tar.gz
RUN mkdir -p /opt/psa/PSASimulator.jl \
    && tar -xzf /tmp/psa.tar.gz -C /opt/psa/PSASimulator.jl --strip-components=1 \
    && rm /tmp/psa.tar.gz \
    && JULIA_PKG_SERVER="$JULIA_PKG_SERVER" julia --project=/opt/psa/PSASimulator.jl -e 'using Pkg; Pkg.instantiate(); Pkg.add("PrecompileTools")' \
    && JULIA_PKG_SERVER="$JULIA_PKG_SERVER" julia -e 'using Pkg; Pkg.add([Pkg.PackageSpec(name="PowerModels", version="0.21.3"), Pkg.PackageSpec(name="Ipopt", version="1.7.0"), Pkg.PackageSpec(name="JuMP", version="1.23.6"), Pkg.PackageSpec(name="JSON", version="0.21.4")]); using PowerModels, Ipopt, JuMP, JSON'

# Former s14_conda_phys environments (meep, openyield, calculix).
COPY support/common/micromamba-linux-64.tar.bz2 /tmp/micromamba.tar.bz2
RUN tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba \
    && rm /tmp/micromamba.tar.bz2 \
    && micromamba create -y -p /opt/conda/envs/meep -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.11 'pymeep=1.29.*' 'numpy=1.26.*' 'scipy=1.13.*' pip \
    && micromamba clean -afy \
    && micromamba create -y -p /opt/conda/envs/openyield -c vlsida-eda -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.9.19 xyce=7.4 suitesparse=5.10.1 trilinos=12.18.1 boost-cpp=1.70.0 fftw=3.3.10 numpy=1.26.4 scipy=1.13.1 pyyaml=6.0.2 pyspice=1.5 pip \
    && micromamba clean -afy \
    && micromamba create -y -p /opt/conda/envs/calculix -c "$CONDA_FORGE_CHANNEL" --override-channels python=3.12 calculix numpy scipy pandas \
    && micromamba clean -afy \
    && rm -f /usr/local/bin/micromamba \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/meep/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" 'numpy<2' 'opencv-python-headless<4.11' \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/meep/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" --no-deps imageruler==0.3.0 \
    && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/conda/envs/openyield/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" pandas==2.2.3 skidl==2.0.1 \
    && ln -sf /opt/conda/envs/calculix/bin/ccx /opt/conda/envs/calculix/bin/ccx_2.21

COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /opt/db_tasks/D772/bench/patch_precompile.py \
    && julia --project=/opt/psa/PSASimulator.jl -e 'using Pkg; Pkg.precompile()' \
    && /opt/conda/envs/meep/bin/python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && /opt/conda/envs/meep/bin/python /opt/db_tasks/D816/bench/precompute_ref.py \
    && rm -f /tmp/prepare_task_payloads.py \
    && chmod -R a+rX /opt/venvs /opt/julia_depot /opt/psa /opt/conda \
    && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench

WORKDIR /tmp
CMD ["sleep", "infinity"]

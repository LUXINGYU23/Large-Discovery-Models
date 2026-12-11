FROM julia:1.10-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG JULIA_PKG_SERVER=""
ENV JULIA_DEPOT_PATH=/opt/julia_depot JULIA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends python3 git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY support/D772/PSASimulator.jl.tar.gz /tmp/psa.tar.gz
RUN mkdir -p /opt/psa/PSASimulator.jl && tar -xzf /tmp/psa.tar.gz -C /opt/psa/PSASimulator.jl --strip-components=1 && rm /tmp/psa.tar.gz && JULIA_PKG_SERVER="$JULIA_PKG_SERVER" julia --project=/opt/psa/PSASimulator.jl -e 'using Pkg; Pkg.instantiate(); Pkg.add("PrecompileTools")'
RUN JULIA_PKG_SERVER="$JULIA_PKG_SERVER" julia -e 'using Pkg; Pkg.add([Pkg.PackageSpec(name="PowerModels", version="0.21.3"), Pkg.PackageSpec(name="Ipopt", version="1.7.0"), Pkg.PackageSpec(name="JuMP", version="1.23.6"), Pkg.PackageSpec(name="JSON", version="0.21.4")]); using PowerModels, Ipopt, JuMP, JSON'
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /opt/db_tasks/D772/bench/patch_precompile.py && julia --project=/opt/psa/PSASimulator.jl -e 'using Pkg; Pkg.precompile()' && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX /opt/julia_depot /opt/psa && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

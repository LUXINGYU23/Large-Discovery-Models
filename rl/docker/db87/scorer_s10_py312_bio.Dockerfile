FROM python:3.12-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends g++ cmake make pkg-config swig ca-certificates libopenblas-dev libboost-math-dev libboost-serialization-dev libhdf5-serial-dev libxml2-dev libxslt1-dev && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/rna312 && python -m venv /opt/venvs/amici
COPY support/D526/requirements.txt /tmp/d526-requirements.txt
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 /opt/venvs/rna312/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" --no-deps --only-binary=:all: --require-hashes -r /tmp/d526-requirements.txt
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" petab==0.10.0 amici==1.2.0
RUN apt-get update && apt-get install -y --no-install-recommends ninja-build && rm -rf /var/lib/apt/lists/*
COPY support/D858/petab-benchmark-problems.tar.gz /tmp/petab.tar.gz
RUN mkdir -p /opt/petab_bench && tar -xzf /tmp/petab.tar.gz -C /opt/petab_bench --strip-components=1 && rm /tmp/petab.tar.gz && AMICI_PARALLEL_COMPILE=8 /opt/venvs/amici/bin/python -c "import petab.v1 as petab, amici.importers.petab.v1 as ap; p=petab.Problem.from_yaml('/opt/petab_bench/Benchmark-Models/Raimundez_PCB2020/Raimundez_PCB2020.yaml'); ap.import_petab_problem(p, output_dir='/opt/amici_raimundez', model_name='Raimundez_PCB2020', generate_sensitivity_code=False, verbose=False)"
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

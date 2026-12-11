FROM ubuntu:24.04
ARG UBUNTU_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG UV_INDEX_URL=https://pypi.org/simple
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C PYTHONDONTWRITEBYTECODE=1
RUN if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then sed -i "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; fi && apt-get update && apt-get install -y --no-install-recommends software-properties-common ca-certificates gnupg && rm -rf /var/lib/apt/lists/*
RUN for i in 1 2 3 4 5; do add-apt-repository -y ppa:opm/ppa && break; sleep 5; done && apt-get update && apt-get install -y --no-install-recommends libopm-simulators-bin python3 python3-pip python3-numpy python3-mako python3-opm-common lammps libgomp1 libx11-6 libxext6 && rm -rf /var/lib/apt/lists/*
COPY support/D855/EnergyPlus-26.2.0-4bd7a1f26f-Linux-Ubuntu24.04-x86_64.tar.gz /tmp/ep.tar.gz
RUN mkdir -p /opt/energyplus && tar -xzf /tmp/ep.tar.gz -C /opt/energyplus --strip-components=1 && rm /tmp/ep.tar.gz
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip3 install --break-system-packages --no-cache-dir -i "$UV_INDEX_URL" /opt/db_tasks/D855/bench/BEM-TestProblems && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

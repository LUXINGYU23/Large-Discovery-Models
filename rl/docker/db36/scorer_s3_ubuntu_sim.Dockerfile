FROM ubuntu:24.04
ARG UBUNTU_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C PYTHONDONTWRITEBYTECODE=1
RUN if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then sed -i "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends software-properties-common ca-certificates gnupg && rm -rf /var/lib/apt/lists/*
RUN for i in 1 2 3 4 5; do add-apt-repository -y ppa:opm/ppa && break; sleep 5; done \
    && apt-get update && apt-get install -y --no-install-recommends libopm-simulators-bin python3 python3-numpy python3-opm-common lammps libgomp1 libx11-6 libxext6 && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends python3-mako && rm -rf /var/lib/apt/lists/*
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm -f /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

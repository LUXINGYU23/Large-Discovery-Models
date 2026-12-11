FROM vlachosgroup/openmkm:latest
USER root
ARG UBUNTU_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG UV_INDEX_URL=https://pypi.org/simple
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1
RUN if [ -f /etc/apt/sources.list ]; then sed -i "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" /etc/apt/sources.list; fi && apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev python-is-python3 && rm -rf /var/lib/apt/lists/* && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip3 install --no-cache-dir -i "$UV_INDEX_URL" 'numpy<2' pandas==1.5.3 'scipy<1.12' openpyxl pyyaml pmutt==1.2.21 'cantera<3'
COPY support/D823/ctml_writer.py /usr/local/lib/python3.8/dist-packages/cantera/ctml_writer.py
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

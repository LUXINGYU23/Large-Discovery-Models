FROM python:3.12-slim-bookworm
ARG UV_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venvs/deeplens \
    && /opt/venvs/deeplens/bin/pip install --no-cache-dir --timeout 120 --retries 5 -i "$UV_INDEX_URL" \
       numpy==2.5.4 scipy==1.18.1 matplotlib==3.11.2 opencv-python-headless==5.1.0.95 scikit-image==0.26.0 \
       einops==0.8.2 tqdm==4.70.1 PyYAML==6.0.4 networkx sympy fsspec jinja2 filelock typing-extensions \
    && /opt/venvs/deeplens/bin/pip install --no-cache-dir --timeout 120 --retries 5 \
       --index-url https://download.pytorch.org/whl/cpu --extra-index-url "$UV_INDEX_URL" \
       torch==2.15.0+cpu torchvision==0.29.2+cpu \
    && /opt/venvs/deeplens/bin/pip install --no-cache-dir --timeout 120 --retries 5 -i "$UV_INDEX_URL" lpips==0.1.4 \
    && git clone https://github.com/vccimaging/DeepLens.git /tmp/DeepLens \
    && git -C /tmp/DeepLens checkout 911bb9d334fce7e20a4407c4506ac683b52ff246 \
    && /opt/venvs/deeplens/bin/pip install --no-cache-dir --no-deps /tmp/DeepLens \
    && rm -rf /tmp/DeepLens
COPY support/D525/requirements.txt /tmp/rna-requirements.txt
RUN python -m venv /opt/venvs/rna312 && /opt/venvs/rna312/bin/pip install --no-cache-dir -i "$UV_INDEX_URL" --no-deps --only-binary=:all: --require-hashes -r /tmp/rna-requirements.txt && rm /tmp/rna-requirements.txt && python -m venv /opt/venvs/epanet
COPY tasks/ /opt/db_tasks/
RUN chmod 755 /opt/db_tasks/D560/bench/libepanet2.so
COPY scorer_manifest.json /opt/bench/scorer_manifest.json
COPY ldm_grade.py /opt/bench/ldm_grade.py
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN python /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks \
    && rm /tmp/prepare_task_payloads.py \
    && chmod -R a+rX,a-w /opt/db_tasks /opt/bench
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /tmp
CMD ["sleep", "infinity"]

FROM python:3.11-slim-bookworm
ARG DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/debian
ARG UV_INDEX_URL=https://pypi.org/simple
ENV PYTHONDONTWRITEBYTECODE=1 COBAYA_PACKAGES=/opt/cobaya_packages SAGADIR=/opt/saga HOSTTYPE=x86_64 FORTRAN=gfortran
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; fi && apt-get update && apt-get install -y --no-install-recommends gcc g++ gfortran cmake make ca-certificates libgomp1 libnetcdf-dev netcdf-bin && rm -rf /var/lib/apt/lists/*
RUN PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install --no-cache-dir -i "$UV_INDEX_URL" numpy==2.2.6 scipy camb==2.0.5 cobaya==3.6.2
COPY support/D857/ /tmp/assets/D857/
COPY support/D859/ /tmp/assets/D859/
COPY support/D860/src/ /tmp/d860-src/
COPY support/D863/ /tmp/assets/D863/
COPY support/D864/ /tmp/assets/D864/
COPY support/D866/ /tmp/assets/D866/
RUN mkdir -p /tmp/clipy /opt/cobaya_packages/data/planck_2018 /opt/cobaya_packages/data/planck_supp_data_and_covmats && tar -xzf /tmp/assets/D857/clipy.tar.gz -C /tmp/clipy --strip-components=1 && PIP_INDEX_URL="$UV_INDEX_URL" PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 pip install --no-cache-dir -i "$UV_INDEX_URL" /tmp/clipy && tar -xzf /tmp/assets/D857/COM_Likelihood_Data-baseline_R3.00.tar.gz -C /opt/cobaya_packages/data/planck_2018 && tar -xzf /tmp/assets/D857/planck_supp_data_and_covmats.tar.gz -C /opt/cobaya_packages/data/planck_supp_data_and_covmats --strip-components=1 && rm -rf /tmp/clipy
RUN mkdir -p /opt/raven_src /opt/bmsc && tar -xzf /tmp/assets/D859/RavenHydroFramework.tar.gz -C /opt/raven_src --strip-components=1 && sed -i 's/PROJECT(Raven CXX)/PROJECT(Raven C CXX)/' /opt/raven_src/CMakeLists.txt && mkdir /opt/raven_src/build && cd /opt/raven_src/build && cmake .. && make -j8 && tar -xzf /tmp/assets/D859/BMSC.tar.gz -C /opt/bmsc --strip-components=1 && rm -rf /opt/bmsc/figures /opt/bmsc/setup_with_results/parameters.zip /opt/bmsc/setup_with_results/results.zip
RUN mkdir -p /opt/saga /opt/cardamom /opt/dssat-csm-os /opt/wheat_bench && tar -xzf /tmp/assets/D863/saga5.5.tar.gz -C /opt/saga --strip-components=1 && tar -xzf /tmp/assets/D864/CARDAMOM_v2.3.tar.gz -C /opt/cardamom --strip-components=1 && tar -xzf /tmp/assets/D866/dssat-csm-os.tar.gz -C /opt/dssat-csm-os --strip-components=1 && tar -xzf /tmp/assets/D866/wheat_bench.tar.gz -C /opt/wheat_bench --strip-components=1 && gcc -O2 /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.c -o /opt/cardamom/C/projects/CARDAMOM_GENERAL/CARDAMOM_RUN_MODEL.exe -lm -lnetcdf && mkdir /opt/dssat-csm-os/build && cd /opt/dssat-csm-os/build && cmake -DCMAKE_BUILD_TYPE=RELEASE -DCMAKE_Fortran_COMPILER=gfortran -DCMAKE_INSTALL_PREFIX=/opt/dssat48 .. && make -j8 && make install && mkdir -p /opt/dssat48/Soil /opt/dssat48/Weather && cp -r /opt/wheat_bench/data/DSSAT48/Soil/* /opt/dssat48/Soil/ && cp -r /opt/wheat_bench/data/DSSAT48/Weather/* /opt/dssat48/Weather/ && rm -rf /opt/dssat-csm-os /opt/wheat_bench/output
RUN printf '#!/bin/sh\nexec /usr/bin/gfortran -std=legacy -fallow-argument-mismatch "$@"\n' > /usr/local/bin/gfortran && chmod +x /usr/local/bin/gfortran && find /opt/saga \( -name '*.mod' -o -name '*.o' \) -delete && cd /opt/saga/src && make objdir && make library snap && rm /usr/local/bin/gfortran
RUN cd /tmp/d860-src/mf2005/make && make mf2005 SYSLIBS='-lc -static' && mkdir -p /tmp/d860-bin && cp mf2005 /tmp/d860-bin/ && cd /tmp/d860-src/mt3dms && for f in mt_utl5.for mt_fmi5.for mt_btn5.for mt_adv5.for mt_dsp5.for mt_ssm5.for mt_rct5.for mt_gcg5.for mt_tob5.for mt_hss5.for mt3dms5.for; do gfortran -O2 -std=legacy -ffixed-line-length-132 -c "$f" || exit 1; done && gfortran -O2 -static -o /tmp/d860-bin/mt3dms *.o && cd /tmp/d860-src/objfunc3 && gfortran -O2 -std=legacy -static -o /tmp/d860-bin/objfunc3 objfunc3.for && rm -rf /tmp/d860-src /tmp/assets
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN mkdir -p /opt/db_tasks/D860/bench/bin && cp /tmp/d860-bin/* /opt/db_tasks/D860/bench/bin/ && rm -rf /tmp/d860-bin && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

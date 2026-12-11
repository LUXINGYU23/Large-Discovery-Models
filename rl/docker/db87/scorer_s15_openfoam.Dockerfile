FROM openfoam/openfoam7-paraview56:latest
USER root
ENTRYPOINT []
ENV PYTHONDONTWRITEBYTECODE=1 WM_PROJECT_DIR=/opt/openfoam7 FOAM_INST_DIR=/opt LD_LIBRARY_PATH=/opt/openfoam7/platforms/linux64GccDPInt32Opt/lib:/opt/openfoam7/platforms/linux64GccDPInt32Opt/lib/openmpi-system:/opt/openfoam7/platforms/linux64GccDPInt32Opt/lib/dummy:/usr/lib/x86_64-linux-gnu/openmpi/lib PATH=/usr/local/bin:/opt/openfoam7/platforms/linux64GccDPInt32Opt/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN /bin/bash -c 'set -e; source /opt/openfoam7/etc/bashrc || true; mkdir -p /tmp/eval_mto/Make; cp /opt/db_tasks/D777/bench/src_eval/evalMTOThermalFluid.C /opt/db_tasks/D777/bench/src_eval/diff.c /tmp/eval_mto/; cp /opt/db_tasks/D777/bench/src_eval/Make_files /tmp/eval_mto/Make/files; cp /opt/db_tasks/D777/bench/src_eval/Make_options /tmp/eval_mto/Make/options; cd /tmp/eval_mto; wmake; install -m 755 evalMTOThermalFluid /usr/local/bin/evalMTOThermalFluid; cd /; rm -rf /tmp/eval_mto; blockMesh -case /opt/db_tasks/D777/bench/case_template' && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

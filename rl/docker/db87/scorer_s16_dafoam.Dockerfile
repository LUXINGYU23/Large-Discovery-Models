FROM dafoam/opt-packages:latest
USER root
COPY tasks/ /opt/db_tasks/
COPY scorer_manifest.json ldm_grade.py /opt/bench/
COPY prepare_task_payloads.py /tmp/prepare_task_payloads.py
RUN ln -sf "$(bash -lc '. /home/dafoamuser/dafoam/loadDAFoam.sh && which python3')" /usr/local/bin/python3 && mkdir -p /opt/db_tasks/D815/bench/case_np4 /opt/db_tasks/D819/bench/case_np4 && tar -xzf /opt/db_tasks/D815/bench/adodg3_case.tar.gz -C /opt/db_tasks/D815/bench/case_np4 && tar -xzf /opt/db_tasks/D819/bench/ubend_case.tar.gz -C /opt/db_tasks/D819/bench/case_np4 && cp -a /opt/db_tasks/D815/bench/case_np4/0.orig /opt/db_tasks/D815/bench/case_np4/0 && sed -i 's/numberOfSubdomains.*/numberOfSubdomains 4;/' /opt/db_tasks/D815/bench/case_np4/system/decomposeParDict /opt/db_tasks/D819/bench/case_np4/system/decomposeParDict && bash -lc '. /home/dafoamuser/dafoam/loadDAFoam.sh && cd /opt/db_tasks/D815/bench/case_np4 && decomposePar > /dev/null' && bash -lc '. /home/dafoamuser/dafoam/loadDAFoam.sh && cd /opt/db_tasks/D819/bench/case_np4 && ./preProcessing.sh > /dev/null && decomposePar > /dev/null' && rm /opt/db_tasks/D815/bench/adodg3_case.tar.gz /opt/db_tasks/D819/bench/ubend_case.tar.gz && python3 /tmp/prepare_task_payloads.py --manifest /opt/bench/scorer_manifest.json --root /opt/db_tasks && rm /tmp/prepare_task_payloads.py && chmod -R a+rX /home/dafoamuser && chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench
WORKDIR /tmp
CMD ["sleep", "infinity"]

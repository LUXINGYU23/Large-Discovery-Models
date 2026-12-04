FROM {agent_image}
WORKDIR /workspace
COPY inputs/ /workspace/inputs/
COPY AGENTS.md /workspace/AGENTS.md
COPY ldm-resources/ /workspace/.ldm-resources/
COPY ldm-agent/ /opt/ldm-agent/
RUN chmod -R a-w /workspace/inputs
ENV LDM_NUDGE_MAX={nudge_max}

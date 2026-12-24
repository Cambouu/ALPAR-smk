# syntax=docker/dockerfile:1.7

# Stage 1: build the standalone Snakemake 9.26.1 worker environment required by
# ALPAR's HTCondor executor (htcondor-wrapper.sh).
FROM condaforge/miniforge3:26.7.2-0@sha256:eeb947cc87d61d46820b123bd7c26e1cbdc4b182ff7d0331e501a32a936b82e3 AS snakemake-builder

ARG SNAKEMAKE_VERSION=9.26.1

RUN mamba create \
      --yes \
      --prefix /opt/snakemake \
      --channel conda-forge \
      --channel bioconda \
      "snakemake-minimal=${SNAKEMAKE_VERSION}" \
 && mamba clean --all --yes

# Stage 2: official pre-compiled gramtools v1.10.0 (bundles libgramtools C++,
# Python CLI, and compatible make_prg 0.2.0). Add bedtools (required by
# pybedtools inside `gramtools build --prgs_bed`) and /opt/snakemake.
FROM quay.io/iqballab/gramtools:v1.10.0@sha256:0617d880692e2735271e6a9e24eec10cc928411b15f5282526fdb2de4c3fa523

ARG ENV_FILE=snakefiles/envs/alpar-smk-gramtools.yaml
ARG ENV_NAME=alpar-smk-gramtools

RUN apt-get update \
 && apt-get install --yes --no-install-recommends bedtools \
 && rm -rf /var/lib/apt/lists/*

COPY ${ENV_FILE} /opt/environment.yaml
COPY --from=snakemake-builder /opt/snakemake /opt/snakemake

# Expose rule tools cleanly in /opt/rule-env/bin without shadowing
# /opt/snakemake/bin/snakemake or system Python.
RUN mkdir -p /opt/rule-env/bin \
 && ln -s /usr/local/bin/gramtools /opt/rule-env/bin/gramtools \
 && ln -s /usr/local/bin/make_prg /opt/rule-env/bin/make_prg \
 && ln -s /usr/bin/bedtools /opt/rule-env/bin/bedtools \
 && ln -s /usr/bin/complementBed /opt/rule-env/bin/complementBed \
 && ln -s /usr/bin/sortBed /opt/rule-env/bin/sortBed

LABEL org.opencontainers.image.title="ALPAR ${ENV_NAME} rule environment" \
      org.opencontainers.image.source="https://github.com/Cambouu/ALPAR-smk" \
      org.opencontainers.image.description="Upstream gramtools v1.10.0 + make_prg 0.2.0 + bedtools with Snakemake worker" \
      io.alpar.conda-environment="${ENV_NAME}"

ENV PATH="/opt/rule-env/bin:/opt/snakemake/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    HOME="/tmp" \
    TMPDIR="/tmp" \
    PYTHONNOUSERSITE="1"

WORKDIR /work

# HTCondor supplies the executable; override upstream ENTRYPOINT ["gramtools"].
ENTRYPOINT []
CMD ["/bin/bash"]

# A pinned Lean 4 toolchain for the K3-Q formalization, built inside a container.
#
# Nothing is installed on the host: the toolchain (elan + Lean) lives only in
# this image. Build it with `lean/docker/build.sh`, then run
# `lean/docker/lake.sh build` from the repository root.
#
# The toolchain version is pinned twice on purpose: here (the image) and in
# `lean/lean-toolchain` (what lake reads). Keep them equal.

FROM docker.io/library/debian:trixie-slim

ARG ELAN_VERSION=4.4.0
ARG LEAN_VERSION=4.36.0

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git xz-utils build-essential \
 && rm -rf /var/lib/apt/lists/*

# elan is the Lean toolchain manager; its release tarball ships `elan-init`.
RUN curl -fsSL \
      "https://github.com/leanprover/elan/releases/download/v${ELAN_VERSION}/elan-x86_64-unknown-linux-gnu.tar.gz" \
      -o /tmp/elan.tar.gz \
 && tar -xzf /tmp/elan.tar.gz -C /tmp \
 && /tmp/elan-init -y --default-toolchain "leanprover/lean4:v${LEAN_VERSION}" \
 && rm -rf /tmp/elan*

ENV PATH="/root/.elan/bin:${PATH}"
ENV ELAN_TOOLCHAIN="leanprover/lean4:v${LEAN_VERSION}"

# Fail the build if the toolchain is not exactly the pinned one.
RUN lean --version | tee /tmp/lean-version.txt \
 && grep -q "Lean (version 4\.36\.0" /tmp/lean-version.txt

WORKDIR /work
CMD ["bash"]

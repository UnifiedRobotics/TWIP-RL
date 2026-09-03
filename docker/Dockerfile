# Self-contained dev image for TWIP-RL — pip/uv install method.
#
# Uses the same install method proven to work on bare-metal DesPins (Isaac Sim 6.0.1.0,
# Python 3.12, no renderer crash) rather than NVIDIA's official NGC pre-built container image.
# That's a deliberate choice, not a downgrade: the NGC image (nvcr.io/nvidia/isaac-sim) is
# a ~10GB+ single-layer pull that isn't documented as faster/more reliable than pip anywhere,
# and was slow enough on a real connection to be impractical for team use. This approach starts
# from a tiny ubuntu:24.04 base and installs Isaac Sim as ordinary Python packages, which also
# means it can reuse a machine's existing uv/pip cache instead of re-downloading everything.
#
# See CAPSTONE/Bench/2026-08-31-twip-rl-isaac-lab-setup.md (CapstoneNotes repo) for why these
# exact versions matter, and the NGC-vs-pip decision writeup in this repo's docker/README.md.

FROM ubuntu:24.04 AS base

ARG ISAACLAB_REF=v3.0.0-beta2.patch1
ARG ISAACSIM_VERSION=6.0.1.0
ARG PYTHON_VERSION=3.12
ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV HOME=/root
ENV ACCEPT_EULA=Y
# NOTE: we tried capping UV_CONCURRENT_DOWNLOADS here, suspecting too much parallelism was
# causing transient connection failures. It didn't fix the failures (attempt 3 still died on a
# different package with the cap in place) and the actual cause turned out to be the build cache
# not persisting across attempts (wrong buildx driver — see docker/README.md). Left uncapped
# now that the real fix (docker-container builder) is in place; the cap was just slowing this
# down for no benefit.
ENV ISAACLAB_PATH=/workspace/IsaacLab
ENV TWIP_RL_PATH=/workspace/twip-rl
ENV VIRTUAL_ENV=${ISAACLAB_PATH}/env_isaaclab
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

SHELL ["/bin/bash", "-c"]

# --- system dependencies ---
# (matches what the bare-metal setup needed: cmake/build-essential for the robomimic
# submodule build, git for cloning Isaac Lab, git-lfs for TWIP-RL's own real twip.usd asset)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    git-lfs \
    curl \
    ca-certificates \
    libglib2.0-0 \
    ncurses-term \
    && rm -rf /var/lib/apt/lists/*

# --- uv, and the Python 3.12 venv Isaac Sim 6.x requires ---
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"
RUN uv venv --python ${PYTHON_VERSION} --seed ${VIRTUAL_ENV}

# --- Isaac Sim + matching CUDA-enabled PyTorch ---
# Cache mount: if this image is built on a machine that already has these packages in its
# uv cache (e.g. from an earlier bare-metal install), this reuses them instead of re-fetching
# over the network. Empty/no-op on a machine building for the first time.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install "isaacsim[all,extscache]==${ISAACSIM_VERSION}" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -U torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

# --- Isaac Lab, cloned at the exact tag TWIP-RL depends on ---
RUN git clone --branch ${ISAACLAB_REF} --depth 1 https://github.com/isaac-sim/IsaacLab.git ${ISAACLAB_PATH} \
    && find ${ISAACLAB_PATH} -type f -name "*.sh" -exec sed -i 's/\r$//' {} + \
    && chmod +x ${ISAACLAB_PATH}/isaaclab.sh

RUN --mount=type=cache,target=/root/.cache/uv \
    cd ${ISAACLAB_PATH} && ./isaaclab.sh --install

# --- TWIP-RL extension, baked in from the local build context ---
# Run `docker build` from the repo root (../) so this context includes the real
# git-lfs-resolved twip.usd — requires git-lfs on the HOST doing the build, not just in-image.
COPY . ${TWIP_RL_PATH}
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -e ${TWIP_RL_PATH}/source/Twip

# --- convenience: activate the venv automatically, land in the project dir ---
RUN echo "source ${VIRTUAL_ENV}/bin/activate" >> ${HOME}/.bashrc && \
    echo "export ISAACLAB_PATH=${ISAACLAB_PATH}" >> ${HOME}/.bashrc && \
    echo "cd ${TWIP_RL_PATH}" >> ${HOME}/.bashrc

WORKDIR ${TWIP_RL_PATH}
ENTRYPOINT ["/bin/bash"]

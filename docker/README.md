# TWIP-RL Docker dev environment

A self-contained container with the exact stack this project needs: Isaac Sim **6.0.1.0**, Isaac Lab **`v3.0.0-beta2.patch1`**, Python **3.12**, and the `Twip` extension installed editable — no manual venv/version wrangling on the host.

## Why pip/uv install, not NVIDIA's pre-built NGC container image

Isaac Lab's own official `docker/` tooling bases on `nvcr.io/nvidia/isaac-sim`, a ~10GB+ single-layer pre-built image. We tried that first and dropped it — not because it's wrong, but because it wasn't documented anywhere as the *better* choice, and in practice it was a ~10GB pull that stalled for well over half an hour making single-digit-percent progress on a real connection. Isaac Lab's docs don't actually explain why Docker uses that image over a pip install; it's just what NVIDIA's own tooling happens to do.

This image instead installs Isaac Sim the same way the bare-metal setup on DesPins does — `uv pip install isaacsim[all,extscache]==6.0.1.0` inside a small `ubuntu:24.04` base — which is a real, community-recognized alternative (see [j3soon/docker-isaac-sim](https://github.com/j3soon/docker-isaac-sim)), not an improvised workaround. Practical upshot: the image starts from a tiny base instead of a giant pre-built one, and on any machine that's already done a bare-metal Isaac Sim install (like DesPins), the build can reuse that machine's existing package cache instead of re-downloading anything.

Full writeup of the investigation (including the NGC-registry-throttling angle we ruled out) is in `CAPSTONE/Bench/` in the CapstoneNotes repo, dated 2026-09-01.

## Host prerequisites

1. **Docker**, with the current user in the `docker` group (no `sudo docker` needed), Compose v2 (`docker compose`, ships with modern Docker)
2. **NVIDIA Container Toolkit** — exposes the GPU inside the container:
   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
3. **A recent NVIDIA driver** — 580.65.06+, 16GB+ VRAM
4. **`git-lfs`**, needed **on the host** before building, so `twip.usd` resolves to the real binary rather than an LFS pointer stub when it's copied into the build context:
   ```bash
   sudo apt install git-lfs && git lfs install
   ```

## Build

From the repo root (not from inside `docker/`):

```bash
git lfs pull   # make sure twip.usd is the real file, not a pointer, before building
docker compose -f docker/docker-compose.yaml build
```

This still downloads real data — Isaac Sim's `[all,extscache]` package set is large regardless of install method — but as ordinary Python packages spread across many parallel-fetchable files rather than one monolithic layer, and standard package-registry infrastructure rather than a separate container registry. Expect a meaningful download on a first build regardless; how long depends on your actual connection.

**If you're building on a machine that already has Isaac Sim installed bare-metal** (its `uv` cache already has these packages), you can seed the build from that cache instead of hitting the network at all for anything already downloaded:

```bash
docker buildx build -f docker/Dockerfile \
  --build-context uvcache=$HOME/.cache/uv \
  -t twip-rl:latest ..
```

(This requires the Dockerfile's `RUN --mount=type=cache,target=/root/.cache/uv` lines to reference `from=uvcache` — not wired up by default since most machines building this won't have a pre-existing cache to seed from. Ask if you want this made the default for a specific machine.)

Isaac Lab's own dependency install (`./isaaclab.sh --install`) is layer-cached by Docker regardless — once it succeeds once, rebuilding after only touching TWIP-RL's own source code doesn't re-run it.

## Run

Headless (training):

```bash
mkdir -p logs   # first run only, avoids the bind mount creating it as root
docker compose -f docker/docker-compose.yaml run --rm twip-rl
```

Lands in a shell inside the container, `cd`'d into the TWIP-RL checkout with the venv already activated. Same commands as bare metal from there:

```bash
python scripts/list_envs.py
python scripts/skrl/train.py --task=Twip-Locomotion-Train --viz none
```

Training checkpoints and TensorBoard logs land in `logs/` on the **host** (bind-mounted), surviving container removal.

With a GUI window (e.g. `play.py --viz kit`):

```bash
xhost +local:root   # once per host login session
docker compose -f docker/docker-compose.yaml -f docker/x11.yaml run --rm twip-rl
```

## What's baked in vs. what's live

The image bakes in a snapshot of `source/` and `scripts/` from the build context at `docker build` time — not a live bind mount of your working tree. If you're actively editing task/reward code, either bind-mount `source/Twip` over `/workspace/twip-rl/source/Twip` in `docker-compose.yaml` (same pattern as the `logs/` mount), or just rebuild after each meaningful change — Docker's layer caching keeps the slow Isaac Sim/Isaac Lab install layers untouched, so rebuilds after the first are fast.

## Gotchas

- **`EULA` is pre-accepted** (`ACCEPT_EULA=Y` baked into the image) so nothing hangs waiting on an interactive prompt the first time something inside the container launches Isaac Sim.
- **If `twip.usd` looks tiny (~130 bytes) inside the container**, git-lfs wasn't set up on the host before building — the build context copied an LFS pointer file instead of the real asset. Run `git lfs pull` and rebuild.
- **GPU not visible inside the container** (`torch.cuda.is_available()` returns `False`) almost always means the NVIDIA Container Toolkit isn't installed/configured on this particular host — a per-host one-time setup, not a per-container issue.
- **`uv pip install isaacsim` step slow/failing**, unrelated to the NGC issue above: this hits `pypi.nvidia.com`, a different host than `nvcr.io` — if this specific step is the bottleneck, that's worth its own fresh diagnosis, not assumed to be the same registry-throttling issue we ruled out for the NGC approach.

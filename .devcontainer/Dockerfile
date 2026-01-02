# SPDX-License-Identifier: CC0-1.0

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
  ca-certificates curl git \
  python3 python3-dev python3-pip python3-venv \
  build-essential pkg-config \
  libgl1 libglx0 libegl1 \
  libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
  libxkbcommon-dev libxkbcommon-x11-dev \
  libx11-6 libxrandr2 libxinerama1 libxcursor1 libxi6 \
  libxkbcommon0 libxkbcommon-x11-0 \
  libglfw3 libglfw3-dev \
  mesa-utils \
  xauth x11-apps \
  && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip setuptools wheel
RUN python3 -m pip install --upgrade pre-commit ruff pyright pytest

WORKDIR /workspaces/triton-windowing

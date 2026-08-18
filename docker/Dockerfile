# pmd-agent dev image
# Runs the melonDS DS libretro core (linux-arm64) + libretro.py headlessly.
# Base: Ubuntu 24.04 LTS (glibc 2.39, Python 3.12 — matches libretro.py's requirement).

FROM ubuntu:24.04

# Core .so needs: libOpenGL (GLVND dispatch; loads fine headless, we use software rendering),
# libpcap (Wi-Fi emulation), standard glibc/libstdc++/libgcc.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        libopengl0 \
        libpcap0.8 \
        libsdl2-2.0-0 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Bake the melonDS DS core into the image (reproducibility: image == emulator artifact).
COPY docker/core/melondsds_libretro.so /opt/cores/melondsds_libretro.so
COPY docker/core/melondsds_libretro.info /opt/cores/melondsds_libretro.info
COPY docker/core/melondsds-LICENSE.txt /opt/cores/melondsds-LICENSE.txt

WORKDIR /app

# Python deps in a venv (pins get locked after first successful install).
COPY requirements.txt /app/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /app/requirements.txt

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

CMD ["python3", "--version"]

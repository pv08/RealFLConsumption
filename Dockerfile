# Imagem da simulação FL (app-server.py / app-client.py).
#
# Base enxuta: o torch 2.9.1 do requirements.txt já traz o CUDA 12.8 nas próprias wheels
# (nvidia-*-cu12), e o driver vem do host pelo `runtime: nvidia`. A base antiga
# (pytorch/pytorch:2.0.1-cuda11.7) trazia um segundo torch + CUDA 11.7 + cache do conda,
# ~6,5 GB que nunca eram usados porque o pip sobrescrevia o torch.
#
# As linhas até o `pip install` são IDÊNTICAS às do Dockerfile.timevae, de propósito: assim
# as duas imagens reaproveitam a mesma camada de ~7 GB em vez de guardar duas cópias.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

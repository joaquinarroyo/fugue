#!/bin/bash
# Script para instalar dependencias del sistema y Python necesarias para los experimentos

set -e

echo "Instalando dependencias..."

# Actualizar índice de paquetes
sudo apt-get update -qq

# Instalar paquetes desde requirements-apt.txt
if [ -f requirements/requirements-apt.txt ]; then
    echo "📦 Instalando paquetes APT desde requirements/requirements-apt.txt..."
    grep -v '^#' requirements/requirements-apt.txt | grep -v '^$' | xargs sudo apt-get install -y -qq
    echo "✅ Dependencias del sistema instaladas"
fi

echo ""

# Instalar paquetes Python desde requirements.txt
if [ -f requirements/requirements-pip.txt ]; then
    echo "📦 Instalando paquetes Python desde requirements/requirements-pip.txt..."
    pip install -r requirements/requirements-pip.txt
    echo "✅ Dependencias de Python instaladas"
fi

echo ""
echo "🔍 Verificando NVIDIA drivers y CUDA..."

# Verificar nvidia-smi
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  ADVERTENCIA: nvidia-smi no encontrado"
    echo "   Instala NVIDIA drivers manualmente"
else
    gpu_output=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) && gpu_ok=true || gpu_ok=false
    if $gpu_ok && ! echo "$gpu_output" | grep -qi "failed\|error"; then
        echo "✅ GPU detectada: $gpu_output"
    else
        echo "⚠️  nvidia-smi no puede comunicarse con el driver NVIDIA"
        # Intentar reparar: rebuild DKMS para el kernel actual
        KVER=$(uname -r)
        DKMS_MOD=$(dkms status 2>/dev/null | grep -i nvidia | head -n1 | awk -F'[,/ ]' '{print $1 "/" $2}') || true
        if [ -n "$DKMS_MOD" ]; then
            echo "🔧 Módulo DKMS encontrado: $DKMS_MOD"
            echo "🔧 Kernel actual: $KVER"
            # Instalar headers del kernel si faltan
            if [ ! -d "/lib/modules/$KVER/build" ]; then
                echo "📦 Instalando linux-headers-$KVER..."
                sudo apt-get install -y -qq "linux-headers-$KVER"
            fi
            # Compilar e instalar módulo NVIDIA para el kernel actual
            echo "🔧 Recompilando módulo NVIDIA para kernel $KVER..."
            sudo dkms install "$DKMS_MOD" -k "$KVER"
            # Cargar el módulo
            echo "🔧 Cargando módulo NVIDIA..."
            sudo modprobe nvidia
            # Verificar de nuevo
            gpu_output=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) && gpu_ok=true || gpu_ok=false
            if $gpu_ok && ! echo "$gpu_output" | grep -qi "failed\|error"; then
                echo "✅ GPU detectada (reparada): $gpu_output"
            else
                echo "❌ No se pudo reparar el driver NVIDIA automáticamente"
            fi
        else
            echo "❌ No se encontró módulo NVIDIA en DKMS"
            echo "   Instala el driver NVIDIA manualmente"
        fi
    fi
fi

# Verificar nvcc
if ! command -v nvcc &> /dev/null; then
    echo "⚠️  ADVERTENCIA: nvcc no encontrado"
    echo "   Instala CUDA toolkit manualmente"
else
    echo "✅ CUDA version: $(nvcc --version | grep 'release' | awk '{print $5}')"
fi

# Instalar CUDA MPS si no está presente
if ! command -v nvidia-cuda-mps-control &> /dev/null; then
    echo "📦 Instalando NVIDIA CUDA MPS..."
    sudo apt-get install -y -qq nvidia-cuda-mps
    echo "✅ CUDA MPS instalado"
else
    echo "✅ CUDA MPS ya instalado"
fi

echo ""
echo "🎉 Setup completado!"
echo ""

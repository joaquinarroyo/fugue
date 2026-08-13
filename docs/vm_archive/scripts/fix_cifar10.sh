#!/usr/bin/env bash
# El mirror de Toronto se cuelga a mitad de descarga. aria2c con 8 conexiones
# saca ~4x y reanuda. Verifica MD5 contra el oficial de torchvision.
set -uo pipefail
pkill -f prefetch_datasets.py 2>/dev/null
sleep 2
cd ~/Tesina/data
t0=$(date +%s)
aria2c -x8 -s8 -q --allow-overwrite=true -o cifar-10-python.tar.gz \
    https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
sz=$(stat -c%s cifar-10-python.tar.gz)
echo "CIFAR-10: $((sz)) bytes en $(( $(date +%s)-t0 ))s"
md5=$(md5sum cifar-10-python.tar.gz | cut -d' ' -f1)
echo "md5 esperado: c58f30108f718f92721af3b95e74349a"
echo "md5 obtenido: $md5"
[[ "$md5" == "c58f30108f718f92721af3b95e74349a" ]] && echo "MD5 OK" || echo "MD5 MAL"

#!/usr/bin/env python3
"""Arma variantes de Parakeet TDT 0.6b v3 para buscar «calidad de FP32 con tamaño de int8».
- mix_fp16enc_int8dec: encoder FP16 + decoder int8 (solo enlaces, para ver qué parte pierde calidad).
- int8_canal: encoder FP32 cuantizado a int8 por canal, solo las multiplicaciones de matrices (MatMul);
  las convoluciones y lo demás quedan en FP32. Decoder int8 de la app.
Uso: cuantizar_parakeet.py <carpeta de salida>"""
import os, sys, glob, shutil
from onnxruntime.quantization import quantize_dynamic, QuantType
out = sys.argv[1]
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots/*'))[0]
app = os.path.expanduser('~/Library/Application Support/ar.juanma.radar/models/parakeet/parakeet-tdt-0.6b-v3-int8')
def base(d):
    os.makedirs(d, exist_ok=True)
    for f in ('config.json', 'vocab.txt', 'nemo128.onnx'):
        src = os.path.join(snap if f == 'config.json' else app, f)
        if not os.path.exists(os.path.join(d, f)): os.symlink(src, os.path.join(d, f))
    if not os.path.exists(f'{d}/decoder_joint-model.int8.onnx'): os.symlink(f'{app}/decoder_joint-model.int8.onnx', f'{d}/decoder_joint-model.int8.onnx')
d = f'{out}/mix_fp16enc_int8dec'; base(d)
if not os.path.exists(f'{d}/encoder-model.int8.onnx'): os.symlink(os.path.realpath(f'{snap}/encoder-model.fp16.onnx'), f'{d}/encoder-model.int8.onnx')
d = f'{out}/int8_canal'; base(d)
if not os.path.exists(f'{d}/encoder-model.int8.onnx'):
    # onnx no acepta que los pesos externos sean enlaces: copia por clonado de APFS (no ocupa disco extra)
    src = f'{out}/_fp32'; os.makedirs(src, exist_ok=True)
    for f in ('encoder-model.onnx', 'encoder-model.onnx.data'):
        if not os.path.exists(f'{src}/{f}'): os.system(f"cp -c '{os.path.realpath(f'{snap}/{f}')}' '{src}/{f}'")
    quantize_dynamic(f'{src}/encoder-model.onnx', f'{d}/encoder-model.int8.onnx', weight_type=QuantType.QInt8,
                     per_channel=True, op_types_to_quantize=['MatMul'], use_external_data_format=False)
print('listo', os.path.getsize(f'{d}/encoder-model.int8.onnx') / 1e6, 'MB')

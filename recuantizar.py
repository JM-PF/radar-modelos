"""Recuantiza un GGUF (pensado para el mmproj de Cohere grande, que viene solo en Q8_0/BF16): cada tensor Q8_0 pasa
a Q5_0 o Q4_0. Tensor por tensor, para no cargar 8 GB en memoria. Uso: recuantizar.py <entrada> <salida> Q5_0|Q4_0"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'llama.cpp/gguf-py'))
import numpy as np, gguf
from gguf import quants, GGMLQuantizationType as T
ent, sal, tipo = sys.argv[1:4]
dest = T[tipo]
r = gguf.GGUFReader(ent)
arch = r.fields['general.architecture'].contents()
w = gguf.GGUFWriter(sal, arch)
for f in r.fields.values():
    if f.name == 'general.architecture' or f.name.startswith('GGUF.'):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
plan = []
for t in r.tensors:
    if t.tensor_type == T.Q8_0 and int(t.shape[0]) % 32 == 0:
        forma = tuple(int(x) for x in reversed(t.shape))  # filas, columnas
        nb = quants.quant_shape_to_byte_shape(forma, dest)
        w.add_tensor_info(t.name, nb, np.dtype(np.uint8), int(np.prod(nb)), dest)
        plan.append((t, True))
    else:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append((t, False))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t, q in plan:
    if q:
        x = quants.dequantize(t.data, T.Q8_0).astype(np.float32)
        w.write_tensor_data(quants.quantize(x, dest))
    else:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
w.close()
print(sal, round(os.path.getsize(sal) / 1e9, 2), 'GB')

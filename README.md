# radar-modelos

Modelos que baja la app Radar. Este repositorio tiene solo archivos de modelos y cómo se armaron: no tiene código de la
app ni datos de nadie.

## parakeet-int8-canal (versión `parakeet-int8-canal-v1`)

`encoder-model.int8-canal.onnx`: el encoder de **NVIDIA Parakeet TDT 0.6B v3**, cuantizado a int8 por canal.

- Modelo original: [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), licencia
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Este archivo es una obra derivada de ese modelo.
- Partimos del export ONNX en FP32 de [istupakov/parakeet-tdt-0.6b-v3-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx)
  (revisión `12905fe4f1766394867ef901b8ef4673a1f4fe2b`).
- Qué se cambió: solo el encoder, con `onnxruntime.quantization.quantize_dynamic` (onnxruntime 1.32.0, onnx 1.24.0),
  pesos int8 con una escala por canal y solo en las multiplicaciones de matrices (MatMul). Ver `cuantizar_parakeet.py`.
- Para qué: el int8 que se usaba antes (una sola escala por tensor) perdía mucha calidad en español. En nuestras
  pruebas, 8,2 % de palabras mal contra 24,0 %, con casi el mismo procesador.
- Se usa con el decoder, el preprocesador y el vocabulario del export de istupakov, sin cambios.

SHA-256: `0c8443ccce3628be720a393ab3a17c181b64c78fd9f43db5358d453c00892610` (883.233.479 bytes).

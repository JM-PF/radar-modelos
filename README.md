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
- Se usa con el decoder, el preprocesador y el vocabulario del export de istupakov, que están en la misma versión,
  sin cambios: `decoder_joint-model.int8.onnx` (SHA-256 `eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70`),
  `nemo128.onnx` (`a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f`) y `vocab.txt`
  (`d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d`).

SHA-256: `0c8443ccce3628be720a393ab3a17c181b64c78fd9f43db5358d453c00892610` (883.233.479 bytes).

## cohere-transcribe-2.0 (versión `cohere-transcribe-2.0-v1`)

Cohere Transcribe 2.0 en GGUF para llama.cpp, la versión grande.

- Modelo original: [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), licencia
  Apache 2.0 (texto en `LICENSE-APACHE-2.0.txt`). Partimos del GGUF de
  [ggml-org/cohere-transcribe-2.0-GGUF](https://huggingface.co/ggml-org/cohere-transcribe-2.0-GGUF) (revisión
  `85835b317ef5a84e574b0fc0bce3e9bb11880f84`).
- `cohere-transcribe-2.0-Q8_0.gguf`: copia sin cambios del de ggml-org.
  SHA-256 `b23eb2c2005438a5650886205076d1028e90c2a79c3cdd7f8ccb398ec9b5b477` (160.928.096 bytes).
- `mmproj-cohere-transcribe-2.0-Q4_0.gguf`: **modificado por nosotros.** Es el encoder de audio, que ggml-org publica en
  Q8_0, recomprimido a Q4_0 (ver `recuantizar.py`). En nuestras pruebas transcribe igual que el Q8_0 y pesa la mitad.
  SHA-256 `404c6ec5744953d6014e5ef7beb19b172b64978c98d038b6bc76d47454f05079`.

## cohere-transcribe-2.0-nano (versión `cohere-transcribe-2.0-nano-v1`)

Copia sin cambios de [ggml-org/cohere-transcribe-2.0-nano-GGUF](https://huggingface.co/ggml-org/cohere-transcribe-2.0-nano-GGUF)
(revisión `5f9f904d20e6f5184dbf8458400d4782dc272b58`), de
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), licencia Apache 2.0.
Se guarda acá para que la app baje siempre el mismo archivo que se midió.

- `cohere-transcribe-2.0-nano-Q8_0.gguf`: SHA-256 `27564359d217fecf66bbc587108004176dadd4d0bfd7b7bde99013da72caba03`.
- `mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf`: SHA-256 `d62d82cb2613505342c83d78e0fee9d4b63aaad858f7c6d71a899e1e1f94c569`.

## voces-campplus (versión `voces-campplus-v1`)

Copia sin cambios de CAM++, el modelo que distingue una voz de otra. Radar lo corre en la computadora de cada uno.

- Modelo original: [iic/speech_campplus_sv_zh_en_16k-common_advanced](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced),
  de [3D-Speaker](https://github.com/modelscope/3D-Speaker) (Alibaba), licencia Apache 2.0 (texto en `LICENSE-APACHE-2.0.txt`).
- Partimos del ONNX que publica [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).
- `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`: SHA-256
  `53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b` (28.281.165 bytes).

Es solo el modelo: acá no hay voces ni huellas de nadie.

## cohere-transcribe-2.0-nano-onnx (versión `cohere-transcribe-2.0-nano-onnx-v1`)

Copia sin cambios de [onnx-community/cohere-transcribe-2.0-nano-ONNX](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX)
(revisión `772ddbc4c50b683b944afd58dc48e1bbc9040797`), de Cohere Transcribe 2.0 nano, licencia Apache 2.0 (texto en
`LICENSE-APACHE-2.0.txt`). Es la versión que usa Radar en Windows. En el original, los archivos `.onnx` están en la carpeta `onnx/`.

- `tokenizer.json`: SHA-256 `e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5`.
- `encoder_model_q4.onnx`: SHA-256 `785079b9d128be0c60875457f9d532d54a3877f9872a508618951c5806341030`.
- `encoder_model_q4.onnx_data`: SHA-256 `455bd3e0856f847048a851f46bdbd1ae1b4e270ba2b1f0e9268bfc94a5e4cfaa`.
- `decoder_model_merged_q4.onnx`: SHA-256 `4cfefda868de8c21a6dc61f1b02866fa9a6a2a6adc665f3fa2ed7d7d4aae2a87`.
- `decoder_model_merged_q4.onnx_data`: SHA-256 `f16753ba8f7be5743b85430768d2f956aee6cf88bd16ca858e2234488a385a67`.

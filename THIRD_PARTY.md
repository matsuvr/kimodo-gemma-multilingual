# Third-party notices

The weights are downloaded from [matsuxr/kimodo-gemma-multilingual](https://huggingface.co/matsuxr/kimodo-gemma-multilingual/tree/40fe2b848023ca502943c651c31dd67baf99d635) and are not redistributed in this code repository.

- EmbeddingGemma 2: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), fine-tuned and quantized to Q8_0. [Apache 2.0 license](https://huggingface.co/matsuxr/kimodo-gemma-multilingual/blob/main/LICENSE-Apache-2.0.txt).
- Kimodo SOMA RP ArdyRep v1.2: Licensed by NVIDIA Corporation under the NVIDIA Open Model License. [License](https://huggingface.co/matsuxr/kimodo-gemma-multilingual/blob/main/LICENSE-NVIDIA-Open-Model.txt), [upstream weights](https://huggingface.co/nvidia/Kimodo-SOMA-RP-ArdyRep-v1.2/commit/032d1ee4725587b04615d765243a9ce40ad17915), [upstream code](https://github.com/nv-tlabs/kimodo) (Apache 2.0). The ONNX model was exported with preprojected root/body conditions and SOMA30 pose outputs.
- [Model notices](https://huggingface.co/matsuxr/kimodo-gemma-multilingual/blob/main/NOTICE.txt).
- [llama.cpp b13006](https://github.com/ggml-org/llama.cpp/tree/b13006), MIT.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime), MIT.
- [AvaAvaDance](https://github.com/matsuvr/AvaAvaDance), MIT. DDIM timestep scheduling follows its Kimodo implementation; the SOMA30 hierarchy follows NVIDIA's SOMA skeleton.

The browser demo uses [Wllama 4.0.0](https://github.com/ngxson/wllama) (MIT) and [ONNX Runtime Web 1.31.1](https://github.com/microsoft/onnxruntime) (MIT).
The Python dependencies retain their own licenses.

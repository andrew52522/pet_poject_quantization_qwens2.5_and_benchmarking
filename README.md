# Qwen2.5 Quantization and Benchmarking

This repository contains Jupyter notebooks demonstrating the process of quantizing large language models (specifically Qwen2.5 7B and 32B) and evaluating their performance and accuracy. The project compares different serving engines (vLLM and SGLang) and tests the quantized models on practical tasks like structured JSON extraction.

All experiments were conducted using a Google Colab Pro environment with an NVIDIA A100 (80GB) GPU.

## Repository Contents

* `quantization_qwen2__32B_and_7B_into_8float.ipynb`: A notebook focused on quantizing Qwen2.5 7B and 32B models into the FP8 format using SGLang/ModelOpt compression tools.
* `quantization_int4_and_benchmarking.ipynb`: A notebook detailing the INT4 (W4A16) quantization process, accuracy evaluation, serving engine benchmarking, and practical JSON extraction testing.

## Methodology

### 1. Quantization Methods
The project explores two primary quantization strategies to reduce model footprint while maintaining reasoning capabilities:
* **FP8 Quantization**: Applied to both 7B and 32B models for efficient inference with minimal accuracy degradation.
* **INT4 Quantization (AWQ/GPTQ)**: Applied to the 7B model using `llmcompressor`. The process uses the `HuggingFaceH4/ultrachat_200k` dataset for activation calibration to protect critical weights (W4A16 scheme, group size 128).

### 2. Accuracy Evaluation
To ensure the quantization process did not destroy the model's logical reasoning, the compressed models were evaluated using the `lm-evaluation-harness`. 
* **Benchmark used**: GSM8K (Grade School Math 8K) with 5-shot prompting.
* The INT4 model successfully retained a high exact match score (~80.4%), proving the calibration was successful.

### 3. Serving Benchmarks (vLLM vs SGLang)
The project includes stress tests to compare the throughput and latency of two leading inference engines.
* **Workload**: Emulated using the `ShareGPT` dataset.
* **Engines**: `vllm.benchmarks.benchmark_serving` and `sglang.bench_serving`.
* Metrics evaluated include requests per second, output tokens per second, and Time To First Token (TTFT).

### 4. Practical Application: JSON Extraction
As a final validation, the INT4 quantized model was deployed via vLLM with zero temperature (`temperature=0.0`) to perform a structured data extraction task. The model successfully parsed unstructured text and outputted strictly valid JSON formats without hallucinations.

## Environment and Dependencies

To replicate the environment, the following primary libraries are required:
* `vllm`
* `sglang`
* `llmcompressor`
* `lm-eval[vllm]`
* `transformers`
* `datasets`

## Usage

The notebooks are designed to run sequentially in a Google Colab environment. They include steps for saving the massive model checkpoints directly to Google Drive to persist data between runtime restarts (which is necessary to avoid CUDA Out-Of-Memory errors during the transition from quantization to deployment).

1. Run the quantization steps to compress the baseline model.
2. Restart the kernel to clear the GPU VRAM.
3. Run the evaluation and benchmarking cells using the paths to the saved quantized weights.

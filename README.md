# Qwen3.8-27B GGUF on vLLM

Serve Unsloth's [Qwen3.8-27B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf) with vLLM's OpenAI-compatible API for text generation.
This project installs a patched GGUF plugin and prepares the model files for the standard `vllm serve` command.

> **Text generation only.** This setup omits the multimodal components of Qwen3.8-27B. 
> The server accepts text prompts and generates text.
> The download skips the multimodal projector, and the server uses a text-only config with `--language-model-only`.


## Environment

- OS: Ubuntu Desktop 22.04 LTS
- GPU: NVIDIA GeForce RTX 4090 * 1
- NVIDIA driver: 620.73.04
- Python: 3.12 (venv)
- vLLM: v0.34.0
- vLLM-GGUF-plugin: v0.0.5

> Building the plugin requires Git, a C++ compiler, and a CUDA Toolkit with `nvcc` that matches the CUDA version used to build PyTorch.
> The setup script uses the CUDA 12.9 PyTorch wheel index.
> If another toolkit version is selected by default, set "CUDA_HOME" to the CUDA 12.9 installation before running `setup`.

> Setup and download require access to GitHub, PyPI, the PyTorch wheel index, and Hugging Face.
> Allow about 14.4 GB for the GGUF, plus space for dependencies and build files.


## Install and prepare the model

Run these commands from the repository root. Skip the first command if you already have a Python 3.12 environment in `.venv`.

```bash
python3.12 -m venv .venv

./scripts/qwen38 setup

./scripts/qwen38 download
```

`setup` installs vLLM and the patched GGUF plugin into `.venv`. See `.build/build-info.txt` for the installed plugin version, source commits, and PyTorch's CUDA version, and `.build/python-packages.txt` for the other installed packages.

`download` fetches the GGUF, tokenizer, and source configuration from pinned Hugging Face revisions.
It extracts `text_config` from the source configuration and writes it as a standalone Hugging Face config with `Qwen3_5ForCausalLM` as the architecture.


## Run with the standard vLLM CLI

Run the example from the repository root. To run it from another working directory, use the absolute path to the repository's `.venv/bin/activate` and set `model_dir` to the absolute path of the prepared model directory.

```bash
source .venv/bin/activate

model_dir="$PWD/models"

vllm serve "$model_dir/qwen38-unsloth/Qwen3.8-27B-UD-IQ4_XS.gguf" \
  --quantization gguf \
  --tokenizer "$model_dir/qwen38-27b" \
  --chat-template "$model_dir/qwen38-27b/chat_template.jinja" \
  --hf-config-path "$model_dir/qwen38-gguf-text-config" \
  --served-model-name qwen38-unsloth \
  --dtype bfloat16 \
  --language-model-only \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.80 \
  --enforce-eager \
  --generation-config vllm
```

You can copy the prepared files to another location or reuse matching assets you already have. The Python environment that runs `vllm` must have the patched plugin installed.

| Path under `models/` | Used by |
| --- | --- |
| `qwen38-unsloth/Qwen3.8-27B-UD-IQ4_XS.gguf` | Positional model argument |
| `qwen38-27b/` containing `tokenizer.json` and `tokenizer_config.json` | `--tokenizer` |
| `qwen38-27b/chat_template.jinja` | `--chat-template` |
| `qwen38-gguf-text-config/config.json` | Pass its parent directory to `--hf-config-path` |

The original `qwen38-27b/config.json` is the input for generating the standalone text config.
Keep the generated config with the tokenizer and GGUF when moving the model files.

For a shortcut with the same defaults, run `./scripts/qwen38 serve`.
The wrapper accepts vLLM options, for example `./scripts/qwen38 serve --port 8001`.


## Check the API

Once the server starts, run these commands in a second terminal.

```bash
curl -fsS http://127.0.0.1:8000/v1/models

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen38-unsloth",
    "messages": [{"role": "user", "content": "What is the capital of Japan? Answer in one word."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 32
  }'
```

The model list should include `qwen38-unsloth`.
The generated text is in `choices[0].message.content`.


## GGUF plugin changes

The setup script builds from plugin commit `497542d` and applies PR #148 so the plugin can import the Qwen configuration classes from Transformers. [Plugin source commit](https://github.com/vllm-project/vllm-gguf-plugin/commit/497542d) · [PR #148](https://github.com/vllm-project/vllm-gguf-plugin/pull/148)
It sets the `qwen3_5_text` architecture to `Qwen3_5ForCausalLM` in both the plugin and the generated text config.

GPU loading and generation with vLLM 0.34.0 and UD-IQ4_XS are pending verification.

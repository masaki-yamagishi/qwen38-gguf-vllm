# Qwen3.8-27B GGUF on vLLM

Serve Unsloth's [Qwen3.8-27B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf) with vLLM's OpenAI-compatible API for text generation.

vLLM v0.34.0 loads GGUF models through an external plugin.
For compatibility with vLLM 0.34.0, the GGUF plugin needs to import the Qwen configuration classes from Transformers.
For text-only serving, this project also maps `qwen3_5_text` to `Qwen3_5ForCausalLM`.
This project applies those fixes and prepares the matching model config for the standard `vllm serve` command.

> **Text generation only.** This setup omits the multimodal components of Qwen3.8-27B.
> The server accepts text prompts and generates text.
> The download skips the multimodal projector, and the server uses a text-only config with `--language-model-only`.


## Environment

- OS: Ubuntu Desktop 22.04 LTS
- GPU: one NVIDIA GeForce RTX 4090 (24 GB VRAM)
- NVIDIA driver: 620.73.04
- CUDA Toolkit: 13.0
- Python: 3.12 (venv)
- vLLM: v0.34.0
- vLLM GGUF plugin: v0.0.5
- CUDA 13.0 wheels installed by `setup`: PyTorch `2.14.0+cu130`, TorchAudio `2.11.0+cu130`, and TorchVision `0.29.0+cu130`

> Building the plugin requires Git, a C++ compiler, and the CUDA Toolkit's `nvcc`.

> Setup and download require access to GitHub, PyPI, the PyTorch wheel index, and Hugging Face.
> Allow about 14.4 GB for the GGUF, plus space for dependencies and build files.


## Install and prepare the model

Run these commands from the repository root.

```bash
python3.12 -m venv .venv

./scripts/qwen38 setup

./scripts/qwen38 download
```

`setup` installs vLLM and the patched GGUF plugin into `.venv`.
See `.build/build-info.txt` for the installed plugin version, source commits, and PyTorch's CUDA version, and `.build/python-packages.txt` for the other installed packages.

`download` fetches the GGUF, tokenizer, and source configuration from pinned Hugging Face revisions.
It extracts `text_config` from the source configuration and writes it as a standalone Hugging Face config with `Qwen3_5ForCausalLM` as the architecture.


## Run with the standard vLLM CLI

Run the example from the repository root.
To run it from another working directory, use the absolute path to the repository's `.venv/bin/activate` and set `model_dir` to the absolute path of the prepared model directory.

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
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --generation-config vllm
```

For a shortcut with the same defaults, run `./scripts/qwen38 serve`.
The wrapper accepts vLLM options, for example `./scripts/qwen38 serve --port 8001`.

The default "FULL_AND_PIECEWISE" mode uses full CUDA Graphs for uniform decode batches and piecewise graphs for other supported batches.
You can disable graph capture with `--enforce-eager`.


### Use model files from another location

If you move the prepared `models/` directory, set `model_dir` to its new path.

The table below maps the files and directories prepared by `./scripts/qwen38 download` to their arguments in the `vllm serve` command above.
Use it to update individual paths if you store the files separately.

|Default path relative to `models/`|Argument to update|
|---|---|
|`qwen38-unsloth/Qwen3.8-27B-UD-IQ4_XS.gguf`|Positional model argument|
|`qwen38-27b/` containing `tokenizer.json` and `tokenizer_config.json` |`--tokenizer`|
|`qwen38-27b/chat_template.jinja` |`--chat-template`|
|`qwen38-gguf-text-config/` containing the generated `config.json`|`--hf-config-path`|

If you run the command from a different Python environment, install the patched GGUF plugin in that environment as well.


## Check the API

Check the server log for the capture result, then run these commands in a second terminal once application startup completes.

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

The setup script builds from plugin commit [Plugin source commit (497542d)](https://github.com/vllm-project/vllm-gguf-plugin/commit/497542d) and applies [PR #148](https://github.com/vllm-project/vllm-gguf-plugin/pull/148) so the plugin can import the Qwen configuration classes from Transformers.
It sets the `qwen3_5_text` architecture to `Qwen3_5ForCausalLM` in both the plugin and the generated text config.

Verified on an RTX 4090 with CUDA 13.0 and vLLM 0.34.0 using "FULL_AND_PIECEWISE".
Startup captured two piecewise graphs and one full graph, using 0.16 GiB of GPU memory for graph capture.

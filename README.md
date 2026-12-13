# Qwen3.8-27B GGUF on vLLM

Serve Unsloth's [Qwen3.8-27B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf) with vLLM's OpenAI-compatible API for text generation.

vLLM v0.35.0 loads GGUF models through an external plugin.
The patched GGUF plugin imports the Qwen configuration classes from Transformers.
For text-only serving, this project also maps `qwen3_5_text` to `Qwen3_5ForCausalLM`.
This project applies those fixes and prepares the matching model config for the standard `vllm serve` command.

> **Text generation only.** This setup omits the multimodal components of Qwen3.8-27B.
> The server accepts text prompts and generates text.
> The download skips the multimodal projector, and the server uses a text-only config with `--language-model-only`.


## Environment

- OS: Ubuntu 26.04.1 LTS
- GPU: 1 × NVIDIA GeForce RTX 4090
- NVIDIA driver: 620.73.04
- CUDA Toolkit: 13.5 (nvcc 13.5.79)
- Python: 3.14.4 (venv)
- vLLM: v0.35.0
- vLLM GGUF plugin: 0.0.5
- PyTorch: 2.14.0+cu130 (CUDA 13.0)
- TorchAudio: 2.11.1 (CUDA 13.2)
- TorchVision: 0.29.2 (CUDA 13.2)

> Building the plugin requires Git, a C++ compiler, and the CUDA Toolkit's NVCC.

> Subcommands `setup` and `download` of [scripts/qwen38](scripts/qwen38) require access to GitHub, PyPI, the PyTorch wheel index, and Hugging Face.
> Allow about 14.4 GB for the GGUF, plus space for dependencies and build files.


## Install and prepare the model

Run these commands from the repository root.

```bash
python3.14 -m venv .venv

./scripts/qwen38 setup

./scripts/qwen38 download
```

`setup` installs vLLM and the patched GGUF plugin into `.venv`.
See `.build/build-info.txt` for the installed plugin version, source commits, and PyTorch's CUDA version, and `.build/python-packages.txt` for the other installed packages.

`download` fetches the GGUF, tokenizer, and source configuration from pinned Hugging Face revisions.
It extracts `text_config` from the source configuration and writes it as a standalone Hugging Face config with `Qwen3_5ForCausalLM` as the architecture.


## Run with the standard vLLM CLI

Run the following command from the repository root to serve with CUDA Graphs in "FULL_AND_PIECEWISE" mode.
To run the command from another directory, activate the virtual environment by sourcing `.venv/bin/activate` using its absolute path, then set `model_dir` to the absolute path of the prepared model directory.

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
The wrapper accepts vLLM options.
For example, run `./scripts/qwen38 serve --port 8001` to use a different port.

"FULL_AND_PIECEWISE" uses full CUDA Graphs for uniform decode batches and piecewise graphs for other supported batches.

To run in eager mode, append `--enforce-eager` to the `vllm serve` command above.
With the wrapper, run `./scripts/qwen38 serve --enforce-eager`.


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

Start the server using the CUDA Graph command above or its wrapper shortcut.
Once application startup completes, run these commands in a second terminal.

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
For this prompt, `choices[0].message.content` should contain only "Tokyo".

With "FULL_AND_PIECEWISE" enabled, vLLM captured two piecewise graphs and one full graph at startup, using 0.16 GiB of GPU memory for capture.


## GGUF plugin changes

The setup script builds from plugin commit [Plugin source commit (497542d)](https://github.com/vllm-project/vllm-gguf-plugin/commit/497542d) and applies [PR #148](https://github.com/vllm-project/vllm-gguf-plugin/pull/148) so the plugin can import the Qwen configuration classes from Transformers.
It sets the `qwen3_5_text` architecture to `Qwen3_5ForCausalLM` in both the plugin and the generated text config.

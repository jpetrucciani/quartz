# Getting Started

`quartz` ships as two lightweight Rust binaries:

- **`qz`** — a single statically linked (`~4.5 MB` musl) pure-Rust multimodal CLI client you install on your laptop, workstation, or CI runners. Zero Python or CUDA dependencies.
- **`quartz`** — the pure-Rust inference server & engine (`quartz serve`) you run on a GPU box (NVIDIA CUDA `sm_80`–`sm_120a`), Apple Silicon Mac (Metal), or CPU server (AVX-512 VNNI / AVX2).

---

## 1. Install `qz` & `quartz`

### Option A: Prebuilt Static Binaries (`static.g7c.us`, fastest)

```bash
# Linux x86_64 (also available: aarch64-linux, aarch64-darwin)
SYS=x86_64-linux

# Install static `qz` CLI
QZ_VER=$(curl -fsSL https://static.g7c.us/qz/latest)
curl -fsSL "https://static.g7c.us/qz/${QZ_VER}/bin/${SYS}/qz" -o ~/.local/bin/qz
chmod +x ~/.local/bin/qz

# Install `quartz` inference server/engine (CUDA-enabled on x86_64-linux, Metal on aarch64-darwin)
Q_VER=$(curl -fsSL https://static.g7c.us/quartz/latest)
curl -fsSL "https://static.g7c.us/quartz/${Q_VER}/bin/${SYS}/quartz" -o ~/.local/bin/quartz
chmod +x ~/.local/bin/quartz

qz --version
quartz --version
```

::: tip Release Archives & Checksums
Every tagged release on [GitHub Releases](https://github.com/jpetrucciani/quartz/releases) includes `qz-<tag>-<system>.tar.gz` and `quartz-<tag>-<system>.tar.gz` with bundled `bash`, `zsh`, and `fish` completions plus `SHA256SUMS.txt`.
:::

### Option B: Nix (`default.nix`)

```bash
# Wrapped `qz` with static musl binary + ffmpeg-headless on PATH + shell completions
nix-build default.nix -A qz
./result/bin/qz --version

# Unwrapped 100% static musl `qz` binary (zero runtime deps)
nix-build default.nix -A qz-unwrapped
```

### Option C: From Source (Cargo)

```bash
git clone https://github.com/jpetrucciani/quartz.git
cd quartz

# Build static musl `qz` CLI
cargo build --manifest-path rust/Cargo.toml --release -p qz-cli

# Build `quartz` server with CUDA (Linux NVIDIA), Metal (macOS), or CPU-only
cargo build --manifest-path rust/Cargo.toml --release -p quartz-server --features cuda
# cargo build --manifest-path rust/Cargo.toml --release -p quartz-server --features metal
# cargo build --manifest-path rust/Cargo.toml --release -p quartz-server
```

---

## 2. Pull a Model (`qz pull`)

Models are hosted on HuggingFace under [`jacobi/quartz-4b`](https://huggingface.co/jacobi/quartz-4b) and [`jacobi/quartz-2b`](https://huggingface.co/jacobi/quartz-2b). Each file is self-contained with the embedded Gemma 4 tokenizer (`__quartz.tokenizer_json`), paired with an isolated lazy-`mmap` `.lm_head.qshard` and (on 4B) three zero-drift specialist LoRA sidecars.

`qz pull` downloads **only the single quantization you ask for**—no `huggingface-cli` or Python required:

| Preset            | Quant               |                Disk Size | Recommended Hardware                                                       |
| ----------------- | ------------------- | -----------------------: | -------------------------------------------------------------------------- |
| `4b` / `4b-nvfp4` | `NVFP4` (`4.5 bpw`) | ~7.0 GiB + 177 MiB LoRAs | Blackwell RTX 5090 / 5080 (`sm_120a`)                                      |
| `4b-int8`         | `INT8`              | ~8.8 GiB + 177 MiB LoRAs | Ampere / Ada / Blackwell (`RTX 3090`, `4090`, `5090`), Apple Silicon 16GB+ |
| `4b-q4_0`         | `Q4_0`              | ~6.8 GiB + 177 MiB LoRAs | Tight VRAM (8–12 GB GPUs) & fast CPU AVX-512/AVX2                          |
| `2b` / `2b-nvfp4` | `NVFP4`             |                 ~4.4 GiB | Ultra-fast Blackwell edge serving                                          |
| `2b-int8`         | `INT8`              |                 ~5.2 GiB | Fast Ampere/Ada/Apple Silicon serving                                      |
| `2b-q4_0`         | `Q4_0`              |                 ~4.4 GiB | Laptops, CPU-only nodes, ultra-low latency                                 |

```bash
# RTX 3090 / 4090 / Apple Silicon: pull 4B INT8 + LoRA sidecars
qz pull 4b-int8

# RTX 5090 (Blackwell): pull 4B NVFP4 + LoRA sidecars
qz pull 4b

# Custom destination directory
qz pull 4b-int8 --dir /srv/models/quartz-4b
```

---

## 3. Start `quartz serve`

On your GPU host (or locally):

```bash
# Auto-discovers <model_dir>/loras/*.lora.safetensors on 4B models!
quartz serve \
  --model ~/.cache/quartz/models/quartz-4b/quartz-4b-v8-int8.safetensors \
  --backend auto
```

To expose it on your private Tailscale / LAN interface with Bearer auth:

```bash
export QUARTZ_API_KEY="$(openssl rand -hex 24)"
quartz serve \
  --model /srv/models/quartz-4b/quartz-4b-v8-int8.safetensors \
  --bind 0.0.0.0:8017 \
  --backend cuda
```

Or run a quick local background daemon managed by `qz`:

```bash
qz daemon start --model ~/.cache/quartz/models/quartz-4b/quartz-4b-v8-int8.safetensors --backend auto
qz daemon status
```

---

## 4. Point `qz` at Your Server

Save the server URL once in `~/.config/quartz/config.toml` (precedence: `--url` > `QUARTZ_URL` > `config.toml` > `http://127.0.0.1:8080`):

```bash
qz config set --url http://gpu-node:8017
# Optional if server requires Bearer auth (keep secrets out of config.toml):
qz config set --api-key-file ~/.config/quartz/api.key

qz status
```

```text
OK http://gpu-node:8017  model=quartz-4b-v8-int8  backend=cuda-nvrtc-resident  quant=int8
```

---

## 5. Enable Shell Tab Completions

Both `qz` and `quartz` generate native completions via `clap_complete` for `bash`, `zsh`, `fish`, `elvish`, and `powershell`:

```bash
# Zsh
qz completions zsh > ~/.zfunc/_qz
quartz completions zsh > ~/.zfunc/_quartz

# Bash
qz completions bash > ~/.local/share/bash-completion/completions/qz
quartz completions bash > ~/.local/share/bash-completion/completions/quartz

# Fish
qz completions fish > ~/.config/fish/completions/qz.fish
quartz completions fish > ~/.config/fish/completions/quartz.fish
```

Now jump into the [Examples & Cookbook →](/examples) to see what you can build with `qz`.

# Local docTR OCR

A standalone command-line OCR utility built on docTR. It recognizes images and
PDFs, prints the recognized text, and can write the complete docTR result,
including word coordinates and confidence values, to JSON.

The project can be called by other applications as an external program. It
does not provide a stable library API.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- A working NVIDIA GPU and compatible driver for the default CUDA configuration

The dependency versions are pinned in `pyproject.toml`: docTR 0.11.0,
PyTorch 2.6.0, and torchvision 0.21.0. PyTorch is installed from its CUDA 11.8
package index. CUDA is required by default; the program reports an error rather
than silently falling back to CPU. To run on CPU, change `device` to `"cpu"` in
`config.toml`.

## Install

From the project directory, create or synchronize the local environment:

```bash
uv sync
```

The `doctr.sh` launcher uses the project's `.venv` and does not install or
synchronize dependencies automatically.

## Usage

Run OCR directly with Python:

```bash
uv run python main.py /path/to/page.png --output result.json
uv run python main.py /path/to/document.pdf --output result.json
```

To use a different configuration file:

```bash
uv run python main.py /path/to/page.png --config /path/to/config.toml
```

Input, output, and explicitly supplied config paths are resolved relative to
the current working directory. The default configuration is `config.toml` in
the project directory. The optional JSON output contains the complete exported
docTR result and a `doctr_info` object with the docTR version and model IDs.
Recognized text is also printed to the terminal.

### Optional `doctr` command

On POSIX systems, create a symlink to the launcher from a directory on your
`PATH`. Run these commands from the project directory:

```bash
mkdir -p "$HOME/bin"
ln -s "$(pwd -P)/doctr.sh" "$HOME/bin/doctr"
```

Then make sure `$HOME/bin` is on `PATH` and run:

```bash
doctr --help
doctr /path/to/page.png --output result.json
doctr /path/to/document.pdf --output result.json
doctr --stop-server
```

The launcher uses the project's `.venv`; it does not depend on the caller's
working directory. Input, output, and config paths still refer to the caller's
current working directory.

## Local model server

On POSIX systems, the first OCR request starts a local server that loads the
models once and reuses them for subsequent requests. It uses a private Unix
socket and does not listen on a network port. The server stops after five
minutes without activity or when its last client exits.

Use `doctr --stop-server` to stop an idle server explicitly. The command fails
and leaves the server running if another client is using it or OCR is in
progress. If the configuration changes, stop the server before making another
OCR request. On other platforms, OCR runs directly in the invoking process.

On first use, model files are downloaded from Hugging Face and stored in the
configured cache directory. Deleting the cache causes the files to be
downloaded again.

## Configuration and models

Edit `config.toml` to change the device, recognition batch size, cache
directory, or model identifiers. Detection and recognition models are
configured separately. Relative cache paths are resolved from the project
directory.

The default models are:

- Detection: [Filiphw/doctr-db-resnet50-detection-v1](https://huggingface.co/Filiphw/doctr-db-resnet50-detection-v1)
- Recognition: [Felix92/doctr-torch-parseq-multilingual-v1](https://huggingface.co/Felix92/doctr-torch-parseq-multilingual-v1)

The default recognition model is multilingual and its vocabulary includes
Czech characters, but this does not guarantee recognition accuracy. Check the
license and trustworthiness of each model repository before use. The default
detection model card does not currently specify a license; verify its terms
before redistribution or other uses that require clear licensing.

Other compatible PyTorch docTR models hosted on Hugging Face can be configured.
Some models may download additional weights during initialization. docTR 0.11
may fall back to unencrypted HTTP if an HTTPS download fails.

## License

The original code in this repository is licensed under GNU GPL-3.0-only; see
the [LICENSE](LICENSE) file. Third-party dependencies and pretrained models
have their own licensing terms, which are not changed by this project license.

## Tests

Run the unit tests with:

```bash
uv run python -m unittest -v
```

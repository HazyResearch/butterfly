Code to accompany the papers [Learning Fast Algorithms for Linear Transforms
Using Butterfly Factorizations](https://arxiv.org/abs/1903.05895) and [Kaleidoscope: An Efficient, Learnable Representation For All Structured Linear Maps](https://openreview.net/forum?id=BkgrBgSYDS).

## Requirements
- Python >= 3.8
- PyTorch >= 1.8
- NumPy
- C++14 compatible compiler
- (Optional) CUDA Toolkit >= 11.0 for GPU support

# Installation

## From source

The package uses modern Python packaging standards (PEP 517/518) with `pyproject.toml`.

### Basic installation
```bash
pip install .
```

### Development installation
```bash
pip install -e ".[dev]"
```

### Example: Creating a conda environment
```bash
conda create --name butterfly python=3.10 pytorch pytorch-cuda=11.8 -c pytorch -c nvidia
conda activate butterfly
pip install -e .
```

### Build options

The build system automatically detects CUDA availability. You can control the build with environment variables:

- `FORCE_CUDA=1`: Force CUDA build even if not auto-detected
- `FORCE_CPU=1`: Build CPU-only version
- `TORCH_CUDA_ARCH_LIST`: Specify CUDA architectures (e.g., `"7.0;7.5;8.0;8.6"`)
- `DEBUG=1`: Build with debug symbols

Example with custom CUDA architectures:
```bash
TORCH_CUDA_ARCH_LIST="8.0;8.6" pip install .
```

# Usage

The butterfly C++/CUDA implementation is in `csrc` and the Python interface is in `torch_butterfly`.

Example usage can be found in `tests/test_butterfly.py`.

The file `torch_butterfly/special.py` shows how to construct butterfly matrices
that perform FFT, inverse FFT, circulant matrix multiplication,
Hadamard transform, and torch.nn.Conv1d with circular padding. The tests in
`tests/test_special.py` demonstrate that these butterfly matrices correctly perform
these operations.


Code to accompany the papers [Learning Fast Algorithms for Linear Transforms
Using Butterfly Factorizations](https://arxiv.org/abs/1903.05895) and [Kaleidoscope: An Efficient, Learnable Representation For All Structured Linear Maps](https://openreview.net/forum?id=BkgrBgSYDS).

## Requirements
python>=3.6
pytorch>=1.8
numpy
scipy

# Installation

To install the torch_butterfly package with CUDA support:
```
python setup.py install
```

An example of creating a conda environment and then installing the package (h/t Nir Ailon):
```
conda create --name butterfly python=3.8 scipy pytorch=1.8.1 cudatoolkit=11.0 -c pytorch
conda activate butterfly
python setup.py install
```

# Usage

The butterfly C++/CUDA implementation is in `csrc` and the Python interface is in `torch_butterfly`.

Example usage can be found in `tests/test_butterfly.py`.

The file `torch_butterfly/special.py` shows how to construct butterfly matrices
that perform FFT, inverse FFT, circulant matrix multiplication,
Hadamard transform, and torch.nn.Conv1d with circular padding. The tests in
`tests/test_special.py` demonstrate that these butterfly matrices correctly perform
these operations.


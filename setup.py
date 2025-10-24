"""Build script for torch_butterfly C++/CUDA extensions."""
import os
import sys
from pathlib import Path

from setuptools import setup

import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME


def get_cuda_version():
    """Get CUDA version from torch or CUDA_HOME."""
    if torch.version.cuda is not None:
        return tuple(int(x) for x in torch.version.cuda.split('.')[:2])
    return None


def get_extensions():
    """Build list of C++/CUDA extensions."""
    # Determine if CUDA is available
    WITH_CUDA = torch.cuda.is_available() and CUDA_HOME is not None

    # Allow override via environment variables
    if os.getenv('FORCE_CUDA', '0') == '1':
        WITH_CUDA = True
    if os.getenv('FORCE_CPU', '0') == '1':
        WITH_CUDA = False

    # Skip building extensions when building docs
    if os.getenv('BUILD_DOCS', '0') == '1':
        return []

    Extension = CppExtension
    define_macros = []
    extra_compile_args = {'cxx': ['-O3']}

    if WITH_CUDA:
        print("Building with CUDA support")
        Extension = CUDAExtension
        define_macros += [('WITH_CUDA', None)]

        # Get NVCC flags from environment or use defaults
        nvcc_flags = os.getenv('NVCC_FLAGS', '').split()

        # Add modern CUDA architectures
        # Support common architectures: Pascal, Volta, Turing, Ampere, Ada Lovelace
        cuda_version = get_cuda_version()

        # Default architectures (can be overridden by TORCH_CUDA_ARCH_LIST)
        if not nvcc_flags:
            # Use gencode for better compatibility
            arch_list = os.getenv('TORCH_CUDA_ARCH_LIST', None)
            if arch_list:
                # Parse TORCH_CUDA_ARCH_LIST if provided
                archs = arch_list.replace('.', '').split(';')
                for arch in archs:
                    arch = arch.strip()
                    if arch:
                        if '+PTX' in arch:
                            arch = arch.replace('+PTX', '')
                            nvcc_flags.append(f'-gencode=arch=compute_{arch},code=compute_{arch}')
                        nvcc_flags.append(f'-gencode=arch=compute_{arch},code=sm_{arch}')
            else:
                # Default: support SM 7.0+ (Volta and newer)
                # This is reasonable for modern systems
                nvcc_flags += [
                    '-gencode=arch=compute_70,code=sm_70',  # Volta
                    '-gencode=arch=compute_75,code=sm_75',  # Turing
                    '-gencode=arch=compute_80,code=sm_80',  # Ampere
                    '-gencode=arch=compute_86,code=sm_86',  # Ampere (RTX 30xx)
                ]
                if cuda_version and cuda_version >= (11, 8):
                    nvcc_flags.append('-gencode=arch=compute_89,code=sm_89')  # Ada Lovelace
                if cuda_version and cuda_version >= (12, 0):
                    nvcc_flags.append('-gencode=arch=compute_90,code=sm_90')  # Hopper

                # Add PTX for forward compatibility
                nvcc_flags.append('-gencode=arch=compute_80,code=compute_80')

        # Add other NVCC flags
        nvcc_flags += [
            '--expt-extended-lambda',
            '--expt-relaxed-constexpr',
            '-O3',
            '--use_fast_math',
        ]

        # Add debug info in debug builds
        if os.getenv('DEBUG', '0') == '1':
            nvcc_flags += ['-g', '-G', '-lineinfo']

        extra_compile_args['nvcc'] = nvcc_flags
    else:
        print("Building CPU-only version (no CUDA support)")

    # Find and build all extensions in csrc/
    extensions_dir = Path(__file__).absolute().parent / 'csrc'
    extensions = []

    for main in extensions_dir.glob('*.cpp'):
        name = main.stem
        sources = [str(main)]

        # Add CPU implementation if it exists
        cpu_impl = extensions_dir / 'cpu' / f'{name}_cpu.cpp'
        if cpu_impl.exists():
            sources.append(str(cpu_impl))

        # Add CUDA implementation if building with CUDA
        cuda_impl = extensions_dir / 'cuda' / f'{name}_cuda.cu'
        if WITH_CUDA and cuda_impl.exists():
            sources.append(str(cuda_impl))

        extension = Extension(
            f'torch_butterfly._{name}',
            sources=sources,
            include_dirs=[str(extensions_dir)],
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
        )
        extensions.append(extension)

    return extensions


if __name__ == '__main__':
    setup(
        ext_modules=get_extensions(),
        cmdclass={
            'build_ext': BuildExtension.with_options(
                no_python_abi_suffix=True,
                use_ninja=True
            )
        },
    )

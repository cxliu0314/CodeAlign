# CodeAlign environment

Use the same Linux x86-64 / NVIDIA GPU environment for OPV2V and DAIR-V2X-C training, checkpoint evaluation, and the pretrained OPV2V m1+m7 example. Use a separate environment rather than installing over an existing HEAL setup.

| Component | Reference version |
| --- | --- |
| Python | 3.7.12 |
| PyTorch / torchvision | 1.10.1 / 0.11.2 |
| PyTorch CUDA runtime | 11.3 |
| spconv / cumm | `spconv-cu116==2.3.6` / `cumm-cu116==0.4.11` |
| torch-scatter | 2.1.1, built against this PyTorch installation |

The `cu116` suffix identifies the spconv and cumm wheel builds; it does not mean you should change the PyTorch CUDA runtime to 11.6. Do not mix spconv 1.x and 2.x in the same environment or assume that a checkpoint written with one version will load correctly with the other.

## Install

From the repository root:

```bash
conda env create -f environment.yml
conda activate codealign
python -m pip install -r requirements.txt
```

To build `torch-scatter`, use a local CUDA 11.3 toolkit with `nvcc` and a compatible host compiler. The Conda runtime alone does not provide `nvcc`. Set `CUDA_HOME` to the toolkit installation on your machine:

```bash
export CUDA_HOME=/path/to/cuda-11.3
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
python -m pip install --no-build-isolation --no-deps torch-scatter==2.1.1
python -m pip install --no-deps -e .
python opencood/utils/setup.py build_ext --inplace
```

## Check the environment

```bash
python -m pip check
python - <<'PY'
import torch
import torch_scatter
import spconv
import spconv.pytorch
import cumm
from opencood.utils import box_overlaps

print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("spconv:", spconv.__version__, "torch-scatter:", torch_scatter.__version__)
assert torch.cuda.is_available(), "No CUDA GPU is visible to PyTorch"
print("GPU:", torch.cuda.get_device_name(0))
PY
```

Then run the [pretrained OPV2V example](EXAMPLE_OPV2V_M1M7.md) on four frames to check the data and checkpoint-loading path. For training, follow the [stage sequence](README.md#training) and verify that each downstream stage loads the intended weights from its predecessor before committing to a full run. For DAIR-V2X-C, follow the [dataset setup](README.md#dataset) for the complemented labels and split files, and use the DAIR evaluation range rather than the OPV2V default.

This setup documents the shared reference stack. Archived checks cover OPV2V training-stage smoke tests and evaluation of existing checkpoints on both datasets; they do not establish a full from-scratch training run on every dataset or GPU.

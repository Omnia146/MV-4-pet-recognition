# One-time environment setup for the CSE480 project on Windows + NVIDIA GPU.
# Run from the repository root:  .\scripts\setup_env.ps1

$ErrorActionPreference = "Stop"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch with CUDA 12.8 wheels (driver 610.88 on this laptop supports it).
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Everything else.
python -m pip install -r requirements.txt

# The project package itself (src/cse480), so scripts, tests and the notebook can import it.
python -m pip install --no-deps -e .

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

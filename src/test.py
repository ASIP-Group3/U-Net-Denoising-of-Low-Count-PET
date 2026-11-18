import torch

# Pick the best available backend: CUDA (HPC / NVIDIA), MPS (Apple Silicon), else CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU (CUDA) is available: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("GPU (MPS) is available!")
else:
    device = torch.device("cpu")
    print("No GPU found, falling back to CPU. Check your installation.")

# Move a tensor to the device to test it
x = torch.ones(5, device=device)
print(f"Tensor is on: {x.device}")
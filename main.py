import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version (torch): {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    x = torch.randn(2, 3, device="cuda")
    y = x @ x.T
    print(f"CUDA tensor op OK, result shape: {y.shape}, device: {y.device}")
else:
    print("CUDA is NOT available. Check NVIDIA driver / CUDA toolkit / torch CUDA build.")
    x = torch.randn(2, 3)
    y = x @ x.T
    print(f"CPU tensor op OK, result shape: {y.shape}, device: {y.device}")
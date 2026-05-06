import torch

# Kiểm tra xem PyTorch có nhận diện được card NVIDIA không
is_cuda_ready = torch.cuda.is_available()
print("CUDA đã sẵn sàng chưa?:", is_cuda_ready)

if is_cuda_ready:
    # In ra tên của Card đồ họa đang được dùng
    print("Tên Card đồ họa:", torch.cuda.get_device_name(0))
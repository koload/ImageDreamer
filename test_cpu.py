import torch

print("--- DIAGNOSTYKA GPU ---")
try:
    cuda_available = torch.cuda.is_available()
    print(f"CUDA dostępne: {cuda_available}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"Liczba urządzeń: {device_count}")
        current_device = torch.cuda.current_device()
        print(f"Aktualne urządzenie ID: {current_device}")
        print(f"Nazwa karty: {torch.cuda.get_device_name(current_device)}")
        
        # Test alokacji pamięci (mały tensor w VRAM)
        x = torch.tensor([1.0, 2.0]).cuda()
        print("Test pamięci VRAM: OK (Tensor załadowany)")
    else:
        print("BŁĄD: PyTorch nie widzi karty graficznej! Działa na CPU.")
except Exception as e:
    print(f"WYJĄTEK KRYTYCZNY: {e}")

input("\nWciśnij Enter aby zamknąć...")
import torch
import os
import multiprocessing

#define a function to select the best device on device
def get_best_device():
    device_name = "cpu"

    #checks for CUDA (NVIDIA only)
    if torch.cuda.is_available():
        device_name = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"NVIDIA GPU selected: {gpu_name}")

    #moves to directml (for supported AMD and Intel GPUs)
    elif "torch_directml" in str(torch.backends.__dict__):
        try:
            import torch_directml
            dml_device = torch_directml.device()
            device_name = "dml"
            print(f"✅DirectML device selected: {dml_device}")
        except Exception:
            pass

    #fallbacks to cpu using all cores (you could remove if not needed)
    else:
        cpu_cores = multiprocessing.cpu_count()
        os.environ["OMP_NUM_THREADS"] = str(cpu_cores)
        os.environ["MKL_NUM_THREADS"] = str(cpu_cores)
        print(f"Using CPU with {cpu_cores} cores (might be unstable).")

    return device_name

"""Print the settings stored inside saved generators. python show_cfg.py file1 file2 ..."""
import sys, torch
for f in sys.argv[1:]:
    ck = torch.load(f, map_location="cpu", weights_only=True)
    cfg = dict(ck.get("configuration", {}))
    keep = {k: cfg.get(k) for k in ["augmentations", "pooling", "kernels_per_group", "mix_dim", "kernel_length", "kernel_width", "temperature", "batch_size", "steps", "resample_every",
                                    "learning_rate", "bias_correction", "variant", "settle", "junction_weight", "initial_noise_dim", "hidden_dim"] if k in cfg}
    print(f.split("/")[-2], "| keys:", sorted(k for k in ck.keys() if k != "state_dict")[:14])
    print("    ", keep)
    env = ck.get("environment"); 
    if env: print("     environment:", {k: env[k] for k in list(env)[:6]})

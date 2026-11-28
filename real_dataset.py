import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

class RealAnimationDataset(Dataset):
    def __init__(self, data_root="input", resolution=128, n_inputs=4, n_targets=16, augment=True):
        self.resolution = resolution
        self.n_inputs = n_inputs
        self.n_targets = n_targets
        self.augment = augment
        
        # Lấy tất cả các subfolder có frame
        all_dirs = [os.path.join(data_root, d) for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
        self.sequences = []
        
        for d in all_dirs:
            # Ưu tiên các thư mục kích thước x4 nhẹ hơn trước để nạp nhanh
            frames = sorted(glob.glob(os.path.join(d, "frame_*.png")))
            if len(frames) >= self.n_targets:
                self.sequences.append(frames)
                
        print(f"[RealAnimationDataset] Loaded {len(self.sequences)} animation sequences from '{data_root}'")

    def __len__(self):
        # Mở rộng số vòng lặp ảo lên 100 lần để tiện train sanity test
        return len(self.sequences) * 25

    def __getitem__(self, idx):
        seq_idx = idx % len(self.sequences)
        frame_paths = self.sequences[seq_idx]
        
        # Chọn đoạn n_targets frames liên tiếp (ví dụ 16 frames đầu tiên của sequence 24 frames)
        max_start = max(0, len(frame_paths) - self.n_targets)
        start_idx = np.random.randint(0, max_start + 1) if (self.augment and max_start > 0) else 0
        selected_paths = frame_paths[start_idx : start_idx + self.n_targets]
        
        target_imgs = []
        for p in selected_paths:
            img = Image.open(p).convert("RGBA")
            # Tạo nền trắng hoặc đen cho alpha mask
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            composite = Image.alpha_composite(bg, img).convert("RGB")
            # Resize về độ phân giải mô hình
            composite = composite.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
            arr = np.array(composite).astype(np.float32) / 255.0
            target_imgs.append(arr)
            
        targets = np.stack(target_imgs) # [T, H, W, 3]
        
        # Chọn n_inputs frame làm keyframes (đầu, giữa, cuối)
        step = (self.n_targets - 1) / (self.n_inputs - 1)
        key_indices = [int(round(i * step)) for i in range(self.n_inputs)]
        
        input_imgs = []
        for kidx in key_indices:
            kframe = targets[kidx].copy()
            # Thêm AI-jitter nhẹ nếu augment=True
            if self.augment:
                shift_x = np.random.randint(-2, 3)
                shift_y = np.random.randint(-2, 3)
                kframe = np.roll(kframe, shift_x, axis=1)
                kframe = np.roll(kframe, shift_y, axis=0)
            input_imgs.append(kframe)
            
        inputs = np.stack(input_imgs) # [N, H, W, 3]
        
        # Convert to Tensor [C, H, W]
        targets_t = torch.from_numpy(targets).permute(0, 3, 1, 2).float() # [T, 3, H, W]
        inputs_t = torch.from_numpy(inputs).permute(0, 3, 1, 2).float()   # [N, 3, H, W]
        
        input_timestamps = torch.tensor([kidx / (self.n_targets - 1) for kidx in key_indices], dtype=torch.float32)
        output_times = torch.linspace(0.0, 1.0, self.n_targets)
        
        return {
            "input": inputs_t,
            "target": targets_t,
            "timestamps": input_timestamps,
            "output_times": output_times
        }

if __name__ == "__main__":
    ds = RealAnimationDataset()
    sample = ds[0]
    print("Sample input shape:", sample["input"].shape)
    print("Sample target shape:", sample["target"].shape)
    print("Timestamps:", sample["timestamps"])

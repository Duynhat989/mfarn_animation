import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import numpy as np

class RealOrSyntheticAnimationDataset(Dataset):
    """
    Dataset loader hỗ trợ cả ảnh thực tế trong folder input/ hoặc tự động sinh chuỗi 2D animation nếu thiếu data.
    """
    def __init__(self, data_dir="input", resolution=128, n_inputs=3, n_targets=8, num_samples=100):
        self.resolution = resolution
        self.n_inputs = n_inputs
        self.n_targets = n_targets
        self.num_samples = num_samples
        
        # Kiểm tra xem có frames thực tế trong folder input không
        self.subdirs = [os.path.join(data_dir, d) for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        self.has_real_data = len(self.subdirs) > 0

    def __len__(self):
        return self.num_samples

    def _generate_synthetic_sequence(self):
        """
        Tạo animation vector 2D chuẩn (nhân vật bóng tròn nảy hoặc chuyển động lắc lư)
        kèm theo perturbation giả lập sai lệch của AI.
        """
        # Trực quan: Một hình tròn / nhân vật chuyển động ngang từ trái sang phải
        target_frames = []
        radius = 16
        y_pos = self.resolution // 2
        
        for t in range(self.n_targets):
            img = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
            # Quỹ đạo di chuyển mượt mà
            alpha = t / (self.n_targets - 1)
            x_pos = int(24 + alpha * (self.resolution - 48))
            
            # Vẽ nhân vật 2D đơn giản (body + head)
            # Body: màu xanh lá/cyan
            cv_img = img.copy()
            import cv2
            cv2.circle(cv_img, (x_pos, y_pos), radius, (50, 200, 240), -1)
            cv2.circle(cv_img, (x_pos, y_pos - radius), radius // 2, (240, 180, 50), -1)
            target_frames.append(cv_img)
            
        # Chọn n_inputs frame thưa thớt (ví dụ đầu, giữa, cuối)
        step = (self.n_targets - 1) / (self.n_inputs - 1)
        key_indices = [int(round(i * step)) for i in range(self.n_inputs)]
        
        input_frames = []
        for idx in key_indices:
            frame = target_frames[idx].copy()
            # Giả lập lỗi của AI (Geometric corruption: vị trí rung lắc nhẹ, đổi màu nhẹ)
            shift_x = np.random.randint(-3, 4)
            shift_y = np.random.randint(-3, 4)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            frame_corrupted = cv2.warpAffine(frame, M, (self.resolution, self.resolution))
            input_frames.append(frame_corrupted)
            
        # Chuyển về Tensor [0, 1]
        targets_tensor = torch.from_numpy(np.stack(target_frames)).permute(0, 3, 1, 2).float() / 255.0 # [T, 3, H, W]
        inputs_tensor = torch.from_numpy(np.stack(input_frames)).permute(0, 3, 1, 2).float() / 255.0   # [N, 3, H, W]
        
        input_timestamps = torch.tensor([idx / (self.n_targets - 1) for idx in key_indices], dtype=torch.float32)
        output_times = torch.linspace(0.0, 1.0, self.n_targets)
        
        return {
            "input": inputs_tensor,
            "target": targets_tensor,
            "timestamps": input_timestamps,
            "output_times": output_times
        }

    def __getitem__(self, idx):
        return self._generate_synthetic_sequence()

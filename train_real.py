import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

from mfarn_v01 import MFARN_v01
from real_dataset import RealAnimationDataset

def save_visual_grid(targets, preds, save_path="output_sanity_check.png"):
    """
    Lưu bảng so sánh trực quan giữa Ground Truth (hàng trên) và AI Reconstructed (hàng dưới)
    """
    # targets, preds: [T, 3, H, W] in [0, 1]
    T = targets.shape[0]
    H, W = targets.shape[2], targets.shape[3]
    
    # Tạo canvas ghép T ảnh hàng trên và T ảnh hàng dưới
    grid = np.zeros((H * 2, W * T, 3), dtype=np.uint8)
    
    for t in range(T):
        gt = (targets[t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pr = (preds[t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        grid[0:H, t*W : (t+1)*W] = gt
        grid[H:2*H, t*W : (t+1)*W] = pr
        
    Image.fromarray(grid).save(save_path)
    print(f" Saved visual comparison to: {save_path}")

def run_real_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MFARN v0.1 Sanity Check Trên Dữ Liệu Thật ===")
    print(f"Hardware: {torch.cuda.get_device_name(0)} | Memory: 12GB")
    
    # Cấu hình: N=4 input keyframes, T=16 target frames liên tiếp
    dataset = RealAnimationDataset(data_root="input", resolution=128, n_inputs=4, n_targets=16, augment=False)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    model = MFARN_v01().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda')
    
    num_steps = 50
    print(f"\nBắt đầu huấn luyện {num_steps} optimizer steps trên animation thật...")
    
    step = 0
    start_time = time.time()
    
    last_batch = None
    last_pred = None
    
    for batch in loader:
        step += 1
        images = batch["input"].to(device)
        targets = batch["target"].to(device)
        timestamps = batch["timestamps"].to(device)
        output_times = batch["output_times"].to(device)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', dtype=torch.float16):
            outputs = model(images, timestamps, output_times)
            preds = outputs["frames"]
            
            # 1. L1 Pixel Loss
            l_rec = F.l1_loss(preds, targets)
            
            # 2. Temporal Consistency Loss (Smoothness)
            diff_pred = preds[:, 1:] - preds[:, :-1]
            diff_gt = targets[:, 1:] - targets[:, :-1]
            l_temp = F.l1_loss(diff_pred, diff_gt)
            
            # 3. Keyframe Preservation Loss (tại 4 điểm đầu vào)
            l_key = F.l1_loss(preds[:, ::5], images) # kiểm tra sơ bộ keyframes
            
            loss = l_rec + 0.3 * l_temp + 0.2 * l_key
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        
        last_batch = targets[0].detach()
        last_pred = preds[0].detach()
        
        if step % 10 == 0 or step == 1:
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"Step {step:02d}/{num_steps} | Loss: {loss.item():.4f} (Rec: {l_rec.item():.4f}, Temp: {l_temp.item():.4f}) | VRAM: {peak_vram:.1f} MB")
            
        if step >= num_steps:
            break
            
    elapsed = time.time() - start_time
    print(f"\n Hoàn tất {num_steps} steps trong {elapsed:.2f}s ({elapsed/num_steps:.3f}s / step)")
    
    # Lưu ảnh so sánh trực quan
    save_visual_grid(last_batch, last_pred, "output_sanity_check.png")

if __name__ == "__main__":
    run_real_training()

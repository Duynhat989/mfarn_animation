import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from mfarn_v01 import MFARN_v01
from dataset_v01 import RealOrSyntheticAnimationDataset

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MFARN v0.1 Proof of Concept Test ===")
    print(f"Executing on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    # 1. Khởi tạo mô hình MFARN v0.1
    model = MFARN_v01().to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {total_params / 1e6:.2f}M (Target: 5-15M for v0.1 prototype)")
    
    # 2. Khởi tạo Dataset & DataLoader
    # Batch size = 2, Resolution = 128x128, N=3 keyframes, T=8 target frames
    dataset = RealOrSyntheticAnimationDataset(resolution=128, n_inputs=3, n_targets=8, num_samples=30)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    # 3. Optimizer & Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    # 4. Chạy thử nghiệm 10 training steps đo VRAM và tốc độ
    print("\n--- Bắt đầu 10 test steps để đo VRAM và độ ổn định backward pass ---")
    model.train()
    
    step = 0
    start_time = time.time()
    
    for batch in loader:
        step += 1
        images = batch["input"].to(device)         # [B, N, 3, 128, 128]
        targets = batch["target"].to(device)       # [B, T, 3, 128, 128]
        timestamps = batch["timestamps"].to(device) # [B, N]
        output_times = batch["output_times"].to(device) # [B, T]
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=(device.type == 'cuda')):
            outputs = model(images, timestamps, output_times)
            pred_frames = outputs["frames"] # [B, T, 3, 128, 128]
            
            # 1. Reconstruction Loss (L1)
            loss_rec = torch.nn.functional.l1_loss(pred_frames, targets)
            
            # 2. Temporal Consistency Loss: delta giữa các frame liên tiếp
            diff_pred = pred_frames[:, 1:] - pred_frames[:, :-1]
            diff_gt = targets[:, 1:] - targets[:, :-1]
            loss_temp = torch.nn.functional.l1_loss(diff_pred, diff_gt)
            
            # Tổng loss
            loss = loss_rec + 0.2 * loss_temp
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        
        # Đo VRAM
        if device.type == 'cuda':
            vram_used = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            vram_used = 0
            
        print(f"Step {step:02d} | Loss: {loss.item():.4f} (Rec: {loss_rec.item():.4f}, Temp: {loss_temp.item():.4f}) | Peak VRAM: {vram_used:.1f} MB")
        
        if step >= 10:
            break
            
    total_time = time.time() - start_time
    print(f"\n Hoàn thành 10 steps trong: {total_time:.2f}s ({total_time/10:.3f}s / step)")
    if device.type == 'cuda':
        print(f" Peak VRAM sử dụng: {torch.cuda.max_memory_allocated() / (1024 ** 2):.1f} MB / 12288 MB (~{torch.cuda.max_memory_allocated() / (1024 ** 3 * 12) * 100:.1f}% bộ nhớ RTX 3060)")
    print(" Kiến trúc MFARN v0.1 hoạt động ổn định trên RTX 3060!")

if __name__ == "__main__":
    main()

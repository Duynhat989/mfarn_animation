import os
import glob
import time
import math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from mfarn_v01 import MFARN_v01
from losses import VGGPerceptualLoss, LaplacianEdgeLoss, SobelEdgeLoss, alpha_iou_loss, alpha_gradient_loss, temporal_cycle_loss

class FastCachedAnimationDatasetRGBA(Dataset):
    def __init__(self, cache_dir=os.path.join("assets", "cache_dataset_128_rgba"), n_inputs=3, n_targets=12):
        self.files = sorted(glob.glob(os.path.join(cache_dir, "*.npy")))
        self.n_inputs = n_inputs
        self.n_targets = n_targets
        self.data = [np.load(f) for f in self.files]
        print(f" Đã nạp thành công {len(self.data)} RGBA sequences ({sum(len(s) for s in self.data)} frames) vào RAM!")

    def __len__(self):
        return 1000000

    def __getitem__(self, idx):
        seq = self.data[idx % len(self.data)]
        max_start = max(0, len(seq) - self.n_targets)
        start = np.random.randint(0, max_start + 1) if max_start > 0 else 0
        target_seq = seq[start : start + self.n_targets].astype(np.float32) / 255.0
        
        step = (self.n_targets - 1) / (self.n_inputs - 1)
        key_indices = [int(round(i * step)) for i in range(self.n_inputs)]
        
        input_seq = []
        for kidx in key_indices:
            kframe = target_seq[kidx].copy()
            sx = np.random.randint(-3, 4)
            sy = np.random.randint(-3, 4)
            kframe = np.roll(kframe, sx, axis=1)
            kframe = np.roll(kframe, sy, axis=0)
            input_seq.append(kframe)
            
        inputs = np.stack(input_seq)
        
        targets_t = torch.from_numpy(target_seq).permute(0, 3, 1, 2).float() # [T, 4, 128, 128]
        inputs_t = torch.from_numpy(inputs).permute(0, 3, 1, 2).float()      # [N, 4, 128, 128]
        
        input_timestamps = torch.tensor([kidx / (self.n_targets - 1) for kidx in key_indices], dtype=torch.float32)
        output_times = torch.linspace(0.0, 1.0, self.n_targets)
        
        return {
            "input": inputs_t,
            "target": targets_t,
            "timestamps": input_timestamps,
            "output_times": output_times
        }

def save_visual_sample_rgba(targets, preds, step, save_dir=os.path.join("assets", "overnight_outputs_rgba")):
    os.makedirs(save_dir, exist_ok=True)
    T = targets.shape[0]
    H, W = targets.shape[2], targets.shape[3]
    
    grid_size = 8
    checker = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        for x in range(W):
            if ((x // grid_size) + (y // grid_size)) % 2 == 0:
                checker[y, x] = [200, 200, 200]
            else:
                checker[y, x] = [255, 255, 255]
                
    canvas = np.zeros((H * 2, W * T, 3), dtype=np.uint8)
    
    for t in range(T):
        gt_rgba = (targets[t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        gt_rgb = gt_rgba[:, :, :3]
        gt_a = gt_rgba[:, :, 3:4].astype(np.float32) / 255.0
        gt_comp = (gt_rgb * gt_a + checker * (1.0 - gt_a)).clip(0, 255).astype(np.uint8)
        
        pr_rgba = (preds[t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pr_rgb = pr_rgba[:, :, :3]
        pr_a = pr_rgba[:, :, 3:4].astype(np.float32) / 255.0
        pr_comp = (pr_rgb * pr_a + checker * (1.0 - pr_a)).clip(0, 255).astype(np.uint8)
        
        canvas[0:H, t*W : (t+1)*W] = gt_comp
        canvas[H:2*H, t*W : (t+1)*W] = pr_comp
        
    save_path = os.path.join(save_dir, f"step_{step:06d}_checkerboard.png")
    Image.fromarray(canvas).save(save_path)
    return save_path

def train_overnight(max_steps=50000, save_every=2500, checkpoint_every=5000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=========================================================================")
    print(f"=== HUẤN LUYỆN MFARN SHARP: VGG PERCEPTUAL + LAPLACIAN HIGH-PASS ===")
    print(f"🔥 Triệt tiêu triệt để hiện tượng bệt màu / nhòe nét mực Anime")
    print(f"1. VGG16 Perceptual Feature Loss (Bắt màu no chuẩn Cel-shading)")
    print(f"2. Laplacian High-Frequency Loss (Đóng cứng đường nét viền tóc/áo)")
    print(f"3. Deformable Attention + AdaIN Identity")
    print(f"4. Alpha Soft IoU + Gradient Loss")
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: 12GB")
    print(f"=========================================================================\n")
    
    ckpt_dir = os.path.join("assets", "checkpoints_rgba")
    out_dir = os.path.join("assets", "overnight_outputs_rgba")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    
    dataset = FastCachedAnimationDatasetRGBA(n_inputs=3, n_targets=12)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0, pin_memory=True)
    
    model = MFARN_v01().to(device)
    vgg_criterion = VGGPerceptualLoss().to(device)
    laplacian_criterion = LaplacianEdgeLoss().to(device)
    sobel_criterion = SobelEdgeLoss().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    
    print("\n--- Bắt đầu huấn luyện MFARN Sharp ---")
    start_time = time.time()
    step = 0
    
    for batch in loader:
        step += 1
        images = batch["input"].to(device, non_blocking=True)       # [B, N, 4, 128, 128]
        targets = batch["target"].to(device, non_blocking=True)     # [B, T, 4, 128, 128]
        timestamps = batch["timestamps"].to(device, non_blocking=True)
        output_times = batch["output_times"].to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast('cuda', dtype=torch.float16):
            outputs = model(images, timestamps, output_times)
            preds = outputs["frames"] # [B, T, 4, 128, 128]
            
            pred_rgb = preds[:, :, :3]
            pred_alpha = preds[:, :, 3:4]
            target_rgb = targets[:, :, :3]
            target_alpha = targets[:, :, 3:4]
            
            B, T, C, H, W = preds.shape
            
            # 1. Masked Color Loss
            l_color = F.l1_loss(pred_rgb * target_alpha, target_rgb * target_alpha)
            
            # 2. VGG Perceptual Loss (Chống bệt màu, giữ độ tương phản chuẩn anime)
            # Reshape B and T for 2D VGG feature extractor
            p_rgb_flat = pred_rgb.reshape(B * T, 3, H, W)
            t_rgb_flat = target_rgb.reshape(B * T, 3, H, W)
            l_vgg = vgg_criterion(p_rgb_flat, t_rgb_flat)
            
            # 3. Laplacian High-Frequency Loss (Khóa độ sắc nét của đường viền bút lông)
            l_lap = laplacian_criterion(p_rgb_flat, t_rgb_flat)
            
            # 4. Alpha Soft IoU + Gradient Loss (Cắt viền trong suốt hoàn hảo)
            l_alpha_l1 = F.l1_loss(pred_alpha, target_alpha)
            l_alpha_iou = alpha_iou_loss(pred_alpha, target_alpha)
            l_alpha_grad = alpha_gradient_loss(pred_alpha, target_alpha)
            l_alpha_total = l_alpha_l1 + 0.5 * l_alpha_iou + 0.2 * l_alpha_grad
            
            # 5. Sobel & Temporal Consistency
            l_sobel = sobel_criterion(preds.reshape(B * T, C, H, W), targets.reshape(B * T, C, H, W))
            diff_pred = preds[:, 1:] - preds[:, :-1]
            diff_gt = targets[:, 1:] - targets[:, :-1]
            l_temp = F.l1_loss(diff_pred, diff_gt)
            
            # 6. Cycle Consistency & Keyframe
            l_cycle = temporal_cycle_loss(preds, is_loop=True)
            l_key = (F.l1_loss(preds[:, 0], images[:, 0]) + 
                     F.l1_loss(preds[:, 5], images[:, 1]) + 
                     F.l1_loss(preds[:, -1], images[:, 2])) / 3.0
            
            # Tổng hợp: Tăng trọng số VGG và Laplacian để diệt màu bệt
            loss = (l_color + 
                    0.25 * l_vgg + 
                    0.35 * l_lap + 
                    1.2 * l_alpha_total + 
                    0.2 * l_sobel + 
                    0.3 * l_temp + 
                    0.15 * l_cycle + 
                    0.3 * l_key)
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        # Logging & Checkpointing
        if step % 500 == 0 or step == 1:
            elapsed = time.time() - start_time
            rate = step / elapsed
            vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            lr = scheduler.get_last_lr()[0]
            est_remaining_h = (max_steps - step) / rate / 3600
            print(f"[{time.strftime('%H:%M:%S')}] Step {step:05d}/{max_steps} | Loss: {loss.item():.4f} (Color: {l_color.item():.3f}, VGG: {l_vgg.item():.3f}, Lap: {l_lap.item():.3f}) | {rate:.2f} it/s | VRAM: {vram:.1f} MB | Còn: ~{est_remaining_h:.1f}h")
            
        if step % save_every == 0 or step == 1:
            save_path = save_visual_sample_rgba(targets[0].detach(), preds[0].detach(), step)
            print(f" -> Đã lưu ảnh so sánh trên nền cờ: {save_path}")
            
        if step % checkpoint_every == 0:
            ckpt_path = os.path.join(ckpt_dir, f"mfarn_sharp_step_{step:06d}.pt")
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": loss.item()
            }, ckpt_path)
            print(f" -> Đã lưu Checkpoint MFARN Sharp: {ckpt_path}")
            
        if step >= max_steps:
            break
            
    total_hours = (time.time() - start_time) / 3600
    print(f"\n HOÀN THÀNH HUẤN LUYỆN MFARN SHARP! Tổng thời gian: {total_hours:.2f} giờ.")
    torch.save(model.state_dict(), os.path.join("assets", "mfarn_sharp_final.pt"))

if __name__ == "__main__":
    train_overnight()

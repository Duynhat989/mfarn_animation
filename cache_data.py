import os
import glob
from PIL import Image
import numpy as np

def cache_all_sequences_rgba(data_root="input", cache_dir=os.path.join("assets", "cache_dataset_128_rgba"), resolution=128):
    os.makedirs(cache_dir, exist_ok=True)
    # Xoá file cũ nếu có
    for f in glob.glob(os.path.join(cache_dir, "*.npy")):
        try: os.remove(f)
        except: pass
        
    all_dirs = [os.path.join(data_root, d) for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    
    seq_count = 0
    total_cached_frames = 0
    
    for d in all_dirs:
        frames = sorted(glob.glob(os.path.join(d, "frame_*.png")) + glob.glob(os.path.join(d, "frame_*.jpg")))
        if len(frames) >= 12:
            seq_imgs = []
            for p in frames:
                # Nạp trực tiếp ảnh RGBA nguyên bản (không dán nền trắng)
                img = Image.open(p).convert("RGBA")
                img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)
                # Mảng [128, 128, 4] với 4 kênh: R, G, B, A
                seq_imgs.append(np.array(img, dtype=np.uint8))
            
            arr = np.stack(seq_imgs) # [T_orig, 128, 128, 4] uint8
            save_name = os.path.join(cache_dir, f"seq_{seq_count:03d}.npy")
            np.save(save_name, arr)
            seq_count += 1
            total_cached_frames += len(frames)
            print(f" Cached RGBA: {os.path.basename(d)[:40]}... ({len(frames)} frames)")
            
    print(f"\n Tổng kết Cache RGBA: {seq_count} sequences ({total_cached_frames} frames) đã lưu ở định dạng RGBA 4 kênh!")

if __name__ == "__main__":
    cache_all_sequences_rgba()

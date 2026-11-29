import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# -------------------------------------------------------------
# 1. Multi-Scale Image Encoder (RGBA 4-channel input)
# -------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act2 = nn.SiLU(inplace=True)
        
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act2(x + res)

class ImageEncoderRGBA(nn.Module):
    """
    Encoder RGBA 4 channels kèm trích xuất đặc trưng nhận dạng nhân vật (Identity Representation)
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1, bias=False), # -> 64x64
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True)
        )
        self.stage1 = ConvBlock(32, 32, stride=1)    # 64x64
        self.stage2 = ConvBlock(32, 64, stride=2)    # 32x32
        self.stage3 = ConvBlock(64, 128, stride=2)   # 16x16
        self.stage4 = ConvBlock(128, 256, stride=2)  # 8x8
        
        # Identity Head: Nén toàn bộ các keyframes thành Global Identity Embedding
        self.id_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.id_proj = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128)
        )

    def forward(self, x):
        # x: [B, N, 4, H, W]
        B, N, C, H, W = x.shape
        x_flat = rearrange(x, 'b n c h w -> (b n) c h w')
        
        f1 = self.stage1(self.stem(x_flat))
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        
        # Nâng cấp 3: Trích xuất Identity Vector chung của nhân vật qua các frame
        f4_pooled = self.id_pool(f4).view(B, N, 256)
        id_vector = self.id_proj(f4_pooled.mean(dim=1)) # [B, 128]
        
        return {
            "f1": rearrange(f1, '(b n) c h w -> b n c h w', b=B, n=N),
            "f2": rearrange(f2, '(b n) c h w -> b n c h w', b=B, n=N),
            "f3": rearrange(f3, '(b n) c h w -> b n c h w', b=B, n=N),
            "f4": rearrange(f4, '(b n) c h w -> b n c h w', b=B, n=N),
            "identity": id_vector # [B, 128]
        }

# -------------------------------------------------------------
# 2. Temporal Understanding Network
# -------------------------------------------------------------
class TemporalUnderstandingV01(nn.Module):
    def __init__(self, d_model=256, nhead=4, num_layers=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.time_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, f4, timestamps):
        B, N, C, H, W = f4.shape
        tokens = self.pool(f4.view(B * N, C, H, W)).view(B, N, C)
        t_emb = self.time_embed(timestamps.unsqueeze(-1))
        tokens = tokens + t_emb
        motion_context = self.transformer(tokens)
        return motion_context

# -------------------------------------------------------------
# 3. Motion Reconstruction Network (Motion Decoder)
# -------------------------------------------------------------
class MotionDecoderV01(nn.Module):
    def __init__(self, d_model=256, nhead=4, num_layers=2):
        super().__init__()
        self.time_query_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.head = nn.Sequential(
            nn.Conv2d(d_model, 128, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 4, kernel_size=3, padding=1)
        )

    def forward(self, motion_context, output_times):
        B, T = output_times.shape
        queries = self.time_query_embed(output_times.unsqueeze(-1))
        latent = self.decoder(tgt=queries, memory=motion_context)
        
        latent_flat = rearrange(latent, 'b t c -> (b t) c 1 1')
        latent_spatial = latent_flat.expand(-1, -1, 8, 8)
        pred = self.head(latent_spatial)
        
        pred = rearrange(pred, '(b t) c h w -> b t c h w', b=B, t=T)
        flow = pred[:, :, :2]
        occlusion = torch.sigmoid(pred[:, :, 2:3])
        confidence = torch.sigmoid(pred[:, :, 3:4])
        
        return {
            "flow": flow,
            "occlusion": occlusion,
            "confidence": confidence,
            "latent": latent
        }

# -------------------------------------------------------------
# Nâng cấp 1: Deformable Spatial Cross-Attention Layer (Thay thế Warp thô khi nhảy bước lớn)
# -------------------------------------------------------------
class DeformableCrossAttention(nn.Module):
    def __init__(self, in_channels=128, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.out_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=in_channels)

    def forward(self, x, context_feature):
        # x: warped feature [BT, C, H, W], context_feature: keyframe feature [BT, C, H, W]
        BT, C, H, W = x.shape
        q = self.q_proj(x).view(BT, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 3, 2)
        k = self.k_proj(context_feature).view(BT, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 2, 3)
        v = self.v_proj(context_feature).view(BT, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 3, 2)
        
        # Scaled dot-product spatial attention
        attn = torch.softmax((q @ k) * ((C // self.num_heads) ** -0.5), dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(BT, C, H, W)
        return self.norm(x + self.out_proj(out))

def warp_features(x, flow):
    B, C, H, W = x.shape
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device),
        torch.linspace(-1, 1, W, device=x.device),
        indexing='ij'
    )
    base_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)
    flow_norm = torch.stack((flow[:, 0] / (W / 2.0), flow[:, 1] / (H / 2.0)), dim=1)
    vgrid = base_grid + flow_norm
    vgrid = rearrange(vgrid, 'b c h w -> b h w c')
    return F.grid_sample(x, vgrid, mode='bilinear', padding_mode='border', align_corners=True)

# -------------------------------------------------------------
# Nâng cấp 3: AdaIN Module (Khóa nhận diện đặc trưng nhân vật)
# -------------------------------------------------------------
class AdaINBlock(nn.Module):
    def __init__(self, num_channels, id_dim=128):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=num_channels, affine=False)
        self.style_proj = nn.Linear(id_dim, num_channels * 2)

    def forward(self, x, id_vector):
        # x: [BT, C, H, W], id_vector: [BT, id_dim]
        style = self.style_proj(id_vector).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = style.chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta

# -------------------------------------------------------------
# 5. Upgraded Frame Generator (Deformable Attention + AdaIN)
# -------------------------------------------------------------
class FrameGeneratorRGBA(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_proj = nn.Linear(256, 64)
        
        # Nâng cấp 1: Deformable Cross-Attention Module
        self.deform_attn = DeformableCrossAttention(in_channels=128, num_heads=4)
        
        # Nâng cấp 3: AdaIN Blocks giữ đặc trưng nhân vật
        self.adain3 = AdaINBlock(64, id_dim=128)
        self.adain2 = AdaINBlock(32, id_dim=128)
        
        self.dec3 = ConvBlock(128 + 2 + 1 + 1 + 64, 64, stride=1) # 16x16
        
        self.up2 = nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1) # 16x16 -> 32x32
        self.dec2 = ConvBlock(64 + 64, 32, stride=1)
        
        self.up1 = nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1) # 32x32 -> 64x64
        self.dec1 = ConvBlock(32 + 32, 16, stride=1)
        
        self.up0 = nn.ConvTranspose2d(16, 16, kernel_size=4, stride=2, padding=1) # 64x64 -> 128x128
        
        self.out_conv = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 4, kernel_size=3, padding=1), # [R, G, B, Alpha]
            nn.Sigmoid()
        )

    def forward(self, features, motion, output_times, input_timestamps):
        B, T, _, H_flow, W_flow = motion["flow"].shape
        _, N, _, H, W = features["f1"].shape
        
        diffs = torch.abs(output_times.unsqueeze(-1) - input_timestamps.unsqueeze(1))
        nearest_idx = torch.argmin(diffs, dim=-1)
        
        batch_indices = torch.arange(B, device=features["f1"].device).unsqueeze(1).expand(B, T)
        
        f3_selected = features["f3"][batch_indices, nearest_idx]
        f2_selected = features["f2"][batch_indices, nearest_idx]
        f1_selected = features["f1"][batch_indices, nearest_idx]
        
        f3_flat = rearrange(f3_selected, 'b t c h w -> (b t) c h w')
        f2_flat = rearrange(f2_selected, 'b t c h w -> (b t) c h w')
        f1_flat = rearrange(f1_selected, 'b t c h w -> (b t) c h w')
        
        flow_flat = rearrange(motion["flow"], 'b t c h w -> (b t) c h w')
        occ_flat = rearrange(motion["occlusion"], 'b t c h w -> (b t) c h w')
        conf_flat = rearrange(motion["confidence"], 'b t c h w -> (b t) c h w')
        latent_flat = rearrange(motion["latent"], 'b t c -> (b t) c')
        
        # Bước nhảy lớn: Warp ban đầu + Deformable Attention bù khuyết tật
        f3_warped = warp_features(f3_flat, flow_flat)
        f3_refined = self.deform_attn(f3_warped, f3_flat)
        
        lat_spatial = self.latent_proj(latent_flat).unsqueeze(-1).unsqueeze(-1).expand(-1, 64, H_flow, W_flow)
        
        # AdaIN Identity Vector
        id_vector_repeated = features["identity"].unsqueeze(1).expand(B, T, -1).reshape(B * T, -1)
        
        x = torch.cat([f3_refined, flow_flat, occ_flat, conf_flat, lat_spatial], dim=1)
        d3 = self.dec3(x)
        d3 = self.adain3(d3, id_vector_repeated)
        
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, f2_flat], dim=1))
        d2 = self.adain2(d2, id_vector_repeated)
        
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, f1_flat], dim=1))
        d0 = self.up0(d1)
        frames = self.out_conv(d0)
        
        frames = rearrange(frames, '(b t) c h w -> b t c h w', b=B, t=T)
        return frames

# -------------------------------------------------------------
# 6. Integrated MFARN v0.2 Professional Module
# -------------------------------------------------------------
class MFARN_v01(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ImageEncoderRGBA()
        self.temporal = TemporalUnderstandingV01(d_model=256, nhead=4, num_layers=3)
        self.motion = MotionDecoderV01(d_model=256, nhead=4, num_layers=2)
        self.generator = FrameGeneratorRGBA()

    def forward(self, images, timestamps, output_times):
        features = self.encoder(images)
        motion_context = self.temporal(features["f4"], timestamps)
        motion = self.motion(motion_context, output_times)
        frames = self.generator(features, motion, output_times, timestamps)
        return {
            "frames": frames,
            "motion": motion,
            "identity": features["identity"]
        }

if __name__ == "__main__":
    model = MFARN_v01()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters in MFARN Professional: {total_params / 1e6:.2f}M")

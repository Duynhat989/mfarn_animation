import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class VGGPerceptualLoss(nn.Module):
    """
    VGG16 Perceptual Loss: Trích xuất đặc trưng hình thái, cấu trúc nét vẽ và độ tương phản
    ở các tầng trung gian (conv1_2, conv2_2, conv3_2).
    Ép ảnh sinh ra không bị bệt màu, không nhòe chi tiết mắt, tóc, trang phục.
    """
    def __init__(self):
        super().__init__()
        # Load VGG16 features và đóng băng toàn bộ trọng số (không tốn dung lượng backprop)
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice1 = nn.Sequential(*[vgg[x] for x in range(4)]).eval()   # relu1_2
        self.slice2 = nn.Sequential(*[vgg[x] for x in range(4, 9)]).eval() # relu2_2
        self.slice3 = nn.Sequential(*[vgg[x] for x in range(9, 16)]).eval() # relu3_3
        
        for p in self.parameters():
            p.requires_grad = False
            
        # Chuẩn hóa ImageNet
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred_rgb, target_rgb):
        # pred_rgb, target_rgb: [B*T, 3, H, W] in [0, 1]
        x = (pred_rgb - self.mean) / self.std
        y = (target_rgb - self.mean) / self.std
        
        h_x1 = self.slice1(x)
        h_y1 = self.slice1(y)
        loss1 = F.l1_loss(h_x1, h_y1)
        
        h_x2 = self.slice2(h_x1)
        h_y2 = self.slice2(h_y1)
        loss2 = F.l1_loss(h_x2, h_y2)
        
        h_x3 = self.slice3(h_x2)
        h_y3 = self.slice3(h_y2)
        loss3 = F.l1_loss(h_x3, h_y3)
        
        return loss1 + loss2 + loss3

class LaplacianEdgeLoss(nn.Module):
    """
    Toán tử Laplacian bậc 2: Lọc dải tần số cao (High-Pass Filter).
    Chỉ đo độ nét của các đường nét mảnh (1-2 pixels) như sợi tóc, đường viền chì.
    """
    def __init__(self):
        super().__init__()
        lap = torch.tensor([[0.,  1., 0.],
                            [1., -4., 1.],
                            [0.,  1., 0.]]).unsqueeze(0).unsqueeze(0)
        self.register_buffer('lap', lap)

    def forward(self, pred, target):
        B, C, H, W = pred.shape
        p_flat = pred.reshape(B * C, 1, H, W)
        t_flat = target.reshape(B * C, 1, H, W)
        
        p_edge = F.conv2d(p_flat, self.lap, padding=1)
        t_edge = F.conv2d(t_flat, self.lap, padding=1)
        return F.l1_loss(p_edge, t_edge)

class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1., 0., 1.],
                                [-2., 0., 2.],
                                [-1., 0., 1.]]).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1., -2., -1.],
                                [ 0.,  0.,  0.],
                                [ 1.,  2.,  1.]]).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def get_edges(self, x):
        B, C, H, W = x.shape
        x_flat = x.reshape(B * C, 1, H, W)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1)
        edges = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return edges.reshape(B, C, H, W)

    def forward(self, pred, target):
        pred_edge = self.get_edges(pred)
        target_edge = self.get_edges(target)
        return F.l1_loss(pred_edge, target_edge)

def alpha_iou_loss(pred_alpha, target_alpha, smooth=1e-5):
    intersection = (pred_alpha * target_alpha).sum(dim=(-1, -2))
    union = pred_alpha.sum(dim=(-1, -2)) + target_alpha.sum(dim=(-1, -2)) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return (1.0 - iou).mean()

def alpha_gradient_loss(pred_alpha, target_alpha):
    dx_pred = torch.abs(pred_alpha[:, :, :, :, 1:] - pred_alpha[:, :, :, :, :-1])
    dy_pred = torch.abs(pred_alpha[:, :, :, 1:, :] - pred_alpha[:, :, :, :-1, :])
    dx_gt = torch.abs(target_alpha[:, :, :, :, 1:] - target_alpha[:, :, :, :, :-1])
    dy_gt = torch.abs(target_alpha[:, :, :, 1:, :] - target_alpha[:, :, :, :-1, :])
    return F.l1_loss(dx_pred, dx_gt) + F.l1_loss(dy_pred, dy_gt)

def temporal_cycle_loss(preds, is_loop=True):
    if not is_loop:
        return torch.tensor(0.0, device=preds.device)
    return F.l1_loss(preds[:, 0], preds[:, -1])

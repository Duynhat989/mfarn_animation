import torch
import torch.nn as nn
import torch.nn.functional as F

class SobelEdgeLoss(nn.Module):
    """
    Trích xuất và bảo toàn đường viền nét vẽ (lineart/nếp gấp/tóc) cho hoạt hình 2D
    sử dụng toán tử Sobel có khả năng tính gradient vi phân.
    """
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
        # x: [B, C, H, W]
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
    """
    Tính Soft IoU Loss cho kênh Alpha trong suốt, đảm bảo thể tích cơ thể nhân vật không bị teo tóp.
    pred_alpha, target_alpha: [B, T, 1, H, W] in [0, 1]
    """
    intersection = (pred_alpha * target_alpha).sum(dim=(-1, -2))
    union = pred_alpha.sum(dim=(-1, -2)) + target_alpha.sum(dim=(-1, -2)) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return (1.0 - iou).mean()

def alpha_gradient_loss(pred_alpha, target_alpha):
    """
    Kiểm soát độ mịn ở mép cắt viền trong suốt, triệt tiêu viền răng cưa và quầng mờ.
    """
    dx_pred = torch.abs(pred_alpha[:, :, :, :, 1:] - pred_alpha[:, :, :, :, :-1])
    dy_pred = torch.abs(pred_alpha[:, :, :, 1:, :] - pred_alpha[:, :, :, :-1, :])
    dx_gt = torch.abs(target_alpha[:, :, :, :, 1:] - target_alpha[:, :, :, :, :-1])
    dy_gt = torch.abs(target_alpha[:, :, :, 1:, :] - target_alpha[:, :, :, :-1, :])
    return F.l1_loss(dx_pred, dx_gt) + F.l1_loss(dy_pred, dy_gt)

def temporal_cycle_loss(preds, is_loop=True):
    """
    Ràng buộc chu kỳ hoạt ảnh Sprite Sheet (Seamless Looping).
    Ép frame cuối cùng khớp mượt mà với frame đầu tiên.
    """
    if not is_loop:
        return torch.tensor(0.0, device=preds.device)
    # So sánh khoảng cách giữa frame đầu (t=0) và frame cuối (t=-1)
    return F.l1_loss(preds[:, 0], preds[:, -1])

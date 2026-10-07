import torch
from torch import nn


def reduction_batch_based(image_loss, M):
    """Batch-based reduction: average over all valid pixels in the batch."""
    divisor = torch.sum(M)
    if divisor == 0:
        return torch.tensor(0.0, device=image_loss.device, requires_grad=True)
    return torch.sum(image_loss) / divisor


class MaskedL1Loss(nn.Module):
    """Masked L1 loss with batch-based reduction."""

    def __init__(self):
        super().__init__()
        self._reduction = reduction_batch_based

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        diff = torch.abs(pred - target) * valid_mask
        per_sample = torch.sum(diff, dim=(1, 2))
        M = torch.sum(valid_mask, dim=(1, 2))
        return self._reduction(per_sample, M)


def _gradient_loss_single(pred, target, mask):
    """Single-scale gradient loss."""
    M = torch.sum(mask, dim=(1, 2))

    diff = pred - target
    diff = diff * mask.float()

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = mask[:, :, 1:] & mask[:, :, :-1]
    grad_x = grad_x * mask_x.float()

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = mask[:, 1:, :] & mask[:, :-1, :]
    grad_y = grad_y * mask_y.float()

    image_loss = torch.sum(grad_x, dim=(1, 2)) + torch.sum(grad_y, dim=(1, 2))
    return reduction_batch_based(image_loss, M)


class GradientLoss(nn.Module):
    """Multi-scale gradient loss (MiDaS-style)."""

    def __init__(self, scales=4):
        super().__init__()
        self.scales = scales

    def forward(self, pred, target, valid_mask):
        total = 0.0
        for scale in range(self.scales):
            step = 2 ** scale
            total += _gradient_loss_single(
                pred[:, ::step, ::step],
                target[:, ::step, ::step],
                valid_mask[:, ::step, ::step],
            )
        return total


class L1GradientLoss(nn.Module):
    """
    L1 + multi-scale gradient loss.
    Recommended for DSM / height estimation tasks.
    """

    def __init__(self, grad_weight=0.25, scales=4):
        super().__init__()
        self.grad_weight = grad_weight
        self.l1 = MaskedL1Loss()
        self.grad = GradientLoss(scales=scales)

    def forward(self, pred, target, valid_mask):
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        return self.l1(pred, target, valid_mask) + self.grad_weight * self.grad(
            pred, target, valid_mask
        )


class SILogLoss(nn.Module):
    """
    Scale-Invariant Log loss (Eigen et al., 2014).
    Penalises relative depth errors regardless of absolute scale.

    loss = sqrt( mean(d^2) - lambda * mean(d)^2 )
    where d = log(pred) - log(target)

    lambda controls the degree of scale-invariance:
      0.0 = fully invariant, 1.0 = standard RMSE in log space.
    Typical values: 0.5 for mixed invariance, 0.85 for metric depth.
    """

    def __init__(self, variance_focus: float = 0.85, eps: float = 1e-4):
        super().__init__()
        self.variance_focus = variance_focus
        self.eps = eps

    def forward(self, pred, target, valid_mask):
        mask = valid_mask.bool()
        pred_m = pred[mask].clamp(min=self.eps)
        target_m = target[mask].clamp(min=self.eps)

        if pred_m.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        diff = torch.log(pred_m) - torch.log(target_m)
        diff_sq_mean = (diff ** 2).mean()
        diff_mean_sq = (diff.mean()) ** 2
        variance = diff_sq_mean - self.variance_focus * diff_mean_sq
        loss = torch.sqrt(torch.clamp(variance, min=0.0))
        return loss


class L1SILogLoss(nn.Module):
    """
    Combined L1 + Scale-Invariant Log loss.
    L1 provides absolute accuracy, SILog ensures scale consistency.
    """

    def __init__(self, silog_weight: float = 0.5, variance_focus: float = 0.85):
        super().__init__()
        self.silog_weight = silog_weight
        self.l1 = MaskedL1Loss()
        self.silog = SILogLoss(variance_focus=variance_focus)

    def forward(self, pred, target, valid_mask):
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        return self.l1(pred, target, valid_mask) + self.silog_weight * self.silog(
            pred, target, valid_mask
        )

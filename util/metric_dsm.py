import torch


@torch.no_grad()
def eval_depth(pred, target, valid_mask):
    """
    Compute regression metrics on masked valid pixels.

    pred, target: [B, H, W] or [H, W]
    valid_mask: bool mask

    Returns dict with s1, delta1, MAE, rmse.
    """
    assert pred.shape == target.shape

    pred_masked = pred.clone()
    target_masked = target.clone()
    pred_masked[~valid_mask] = 0.0
    target_masked[~valid_mask] = 0.0

    eps = 1e-6
    valid_pred = pred[valid_mask] + eps
    valid_target = target[valid_mask] + eps

    if valid_pred.numel() > 0:
        thresh = torch.max(valid_target / valid_pred, valid_pred / valid_target)
        s1 = torch.sum(thresh < 1.1).float() / len(thresh)
        delta1 = torch.sum(thresh < 1.25).float() / len(thresh)
    else:
        s1 = torch.tensor(0.0, device=pred.device)
        delta1 = torch.tensor(0.0, device=pred.device)

    diff = pred_masked - target_masked
    mae = torch.mean(torch.abs(diff))
    rmse = torch.sqrt(torch.mean(diff ** 2))

    return {
        "s1": s1.item(),
        "delta1": delta1.item(),
        "MAE": mae.item(),
        "rmse": rmse.item(),
    }

import torch


@torch.no_grad()
def eval_depth(
    pred,
    target,
    valid_mask,
    zero_band=0.5,
    absolute_tolerance=0.5,
):
    """
    Compute regression metrics on valid pixels.

    pred, target:
        [B, H, W] or [H, W]

    valid_mask:
        bool mask with same shape as pred/target

    zero_band:
        Targets with abs(target) < zero_band are considered "near zero"
        for the protected metrics.

    absolute_tolerance:
        Maximum absolute error accepted inside the zero band.

    Returns:
        s1:
            Multiplicative accuracy with threshold 1.10.

        delta1:
            Multiplicative accuracy with threshold 1.25.

        signed_s1:
            Sign-aware multiplicative metric with threshold 1.10.

        signed_delta1:
            Sign-aware multiplicative metric with threshold 1.25.

        protected_s1:
            Same as signed_s1 outside zero_band.
            Inside zero_band, uses absolute error < absolute_tolerance.

        protected_delta1:
            Same as signed_delta1 outside zero_band.
            Inside zero_band, uses absolute error < absolute_tolerance.

        MAE:
            Mean absolute error on valid pixels.

        rmse:
            Root mean squared error on valid pixels.
    """
    assert pred.shape == target.shape
    assert valid_mask.shape == pred.shape

    eps = 1e-6

    # Select only valid pixels
    valid_pred = pred[valid_mask]
    valid_target = target[valid_mask]

    if valid_pred.numel() == 0:
        zero = torch.tensor(0.0, device=pred.device)

        return {
            "s1": zero.item(),
            "delta1": zero.item(),
            "signed_s1": zero.item(),
            "signed_delta1": zero.item(),
            "protected_s1": zero.item(),
            "protected_delta1": zero.item(),
            "MAE": zero.item(),
            "rmse": zero.item(),
        }

    # ------------------------------------------------------------------
    # Common quantities
    # ------------------------------------------------------------------

    abs_pred = torch.abs(valid_pred)
    abs_target = torch.abs(valid_target)

    # Correct sign.
    #
    # torch.sign:
    #   negative -> -1
    #   zero     ->  0
    #   positive -> +1
    same_sign = torch.sign(valid_pred) == torch.sign(valid_target)

    # Multiplicative error computed on magnitude.
    #
    # ratio = 1.0 -> perfect magnitude prediction
    # ratio = 1.1 -> ~10% multiplicative discrepancy
    # ratio = 1.25 -> delta1 threshold
    ratio = torch.maximum(
        abs_target / abs_pred.clamp_min(eps),
        abs_pred / abs_target.clamp_min(eps),
    )

    # Standard unsigned depth metrics. These are the primary metrics for
    # non-negative targets and predictions.
    s1 = (ratio < 1.10).float().mean()
    delta1 = (ratio < 1.25).float().mean()

    # ------------------------------------------------------------------
    # 1. SIGNED metrics WITHOUT protected zero band
    # ------------------------------------------------------------------

    correct_signed_s1 = same_sign & (ratio < 1.10)
    correct_signed_delta1 = same_sign & (ratio < 1.25)

    signed_s1 = correct_signed_s1.float().mean()
    signed_delta1 = correct_signed_delta1.float().mean()

    # ------------------------------------------------------------------
    # 2. SIGNED metrics WITH protected zero band
    # ------------------------------------------------------------------

    near_zero = abs_target < zero_band

    # Inside the protected band:
    # use absolute error instead of relative/multiplicative error.
    abs_error = torch.abs(valid_pred - valid_target)

    correct_near_zero = (
        near_zero
        & (abs_error < absolute_tolerance)
    )

    # Outside the protected band:
    # require both correct sign and multiplicative accuracy.
    correct_protected_s1 = (
        (~near_zero)
        & same_sign
        & (ratio < 1.10)
    )

    correct_protected_delta1 = (
        (~near_zero)
        & same_sign
        & (ratio < 1.25)
    )

    protected_s1 = (
        correct_near_zero | correct_protected_s1
    ).float().mean()

    protected_delta1 = (
        correct_near_zero | correct_protected_delta1
    ).float().mean()

    # ------------------------------------------------------------------
    # Standard regression metrics
    # ------------------------------------------------------------------

    diff = valid_pred - valid_target

    mae = torch.mean(torch.abs(diff))
    rmse = torch.sqrt(torch.mean(diff ** 2))

    return {
        "s1": s1.item(),
        "delta1": delta1.item(),
        "signed_s1": signed_s1.item(),
        "signed_delta1": signed_delta1.item(),
        "protected_s1": protected_s1.item(),
        "protected_delta1": protected_delta1.item(),
        "MAE": mae.item(),
        "rmse": rmse.item(),
    }

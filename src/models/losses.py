"""
losses.py — Loss functions for sky-image tracker control.

Four loss functions that represent different ways of training the model,
each encoding a different belief about what matters:

1. AngleMSELoss      — Penalise angular error (current baseline).
2. POARegretLoss     — Penalise energy lost vs. the perfect angle.
3. ActionClassLoss   — Classify: track the sun, go horizontal, or intermediate.
4. HorizonRegretLoss — Minimise cumulative energy regret over a time window.

Losses (2) and (4) require a precomputed POA curve for each sample —
a lookup table of POA irradiance at a grid of candidate tracker angles.
The dataset returns this as batch["poa_curve"] (B, G) where G is the
number of grid angles, and batch["optimal_poa"] (B,).

Why precompute?
    Computing Perez transposition on-the-fly in the training loop would
    require calling pvlib per batch per angle, which is orders of magnitude
    slower.  Instead, we sweep angles once at dataset-init time using
    pvlib's vectorised numpy implementation, store the result as a flat
    array, and use fast differentiable interpolation during training.

Usage
-----
    from losses import AngleMSELoss, POARegretLoss, ActionClassLoss, HorizonRegretLoss

    criterion = POARegretLoss(angle_grid=ds.poa_angle_grid)
    loss = criterion(pred_angle, batch)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Differentiable POA lookup
# ---------------------------------------------------------------------------

def interp_poa(pred_angle: torch.Tensor,
               angle_grid: torch.Tensor,
               poa_curve: torch.Tensor) -> torch.Tensor:
    """
    Differentiable linear interpolation into precomputed POA curves.

    Given a predicted tracker angle, look up the expected POA irradiance
    from the precomputed curve.  Gradients flow back through the predicted
    angle so the model learns to pick higher-POA angles.

    Parameters
    ----------
    pred_angle : (B,)  predicted tracker rotation angles in degrees
    angle_grid : (G,)  sorted grid of angles at which POA was precomputed
                        e.g. tensor([-60, -55, -50, ..., 55, 60])
    poa_curve  : (B, G) POA irradiance at each grid angle for each sample

    Returns
    -------
    (B,) interpolated POA at the predicted angle — fully differentiable
         w.r.t. pred_angle.

    How it works (step by step)
    ---------------------------
    1. Map pred_angle into a fractional index on [0, G-1]:
           frac_idx = (pred_angle - grid_min) / (grid_max - grid_min) * (G - 1)
    2. Clamp to valid range so we don't read outside the table.
    3. Find the two nearest grid neighbours (lo, hi) and the interpolation
       weight α = fractional part of frac_idx.
    4. Return  (1 - α) * POA[lo] + α * POA[hi].

    Because α depends linearly on pred_angle, the gradient
    d(POA)/d(pred_angle) is simply (POA[hi] - POA[lo]) / grid_spacing,
    which is the local slope of the POA curve — exactly what the
    optimiser needs to push the angle toward higher energy.
    """
    G = angle_grid.shape[0]
    grid_min = angle_grid[0]
    grid_max = angle_grid[-1]

    # Step 1-2: normalise to fractional index and clamp
    frac_idx = (pred_angle - grid_min) / (grid_max - grid_min) * (G - 1)
    frac_idx = frac_idx.clamp(0, G - 1 - 1e-6)

    # Step 3: integer neighbours and weight
    idx_lo = frac_idx.long()                          # (B,)
    idx_hi = (idx_lo + 1).clamp(max=G - 1)            # (B,)
    alpha = frac_idx - idx_lo.float()                  # (B,) in [0, 1)

    # Step 4: gather and lerp
    lo_val = poa_curve.gather(1, idx_lo.unsqueeze(1)).squeeze(1)  # (B,)
    hi_val = poa_curve.gather(1, idx_hi.unsqueeze(1)).squeeze(1)  # (B,)
    return lo_val + alpha * (hi_val - lo_val)


# ---------------------------------------------------------------------------
# Loss 1: Angle MSE  (baseline — what we already use)
# ---------------------------------------------------------------------------

class AngleMSELoss(nn.Module):
    """
    Mean squared error on the predicted vs. true optimal tracker angle.

    This is the simplest loss and a reasonable starting point.  Its weakness
    is that it treats all angular errors equally: a 5° error on a clear day
    (where the POA-vs-angle curve is flat near the peak) costs the same as
    a 5° error on a cloudy day (where it may cause a large energy loss).
    """

    def forward(self, pred_angle: torch.Tensor, batch: dict) -> torch.Tensor:
        return F.mse_loss(pred_angle, batch["angle"].to(pred_angle.device))


# ---------------------------------------------------------------------------
# Loss 2: POA Regret  (energy-aligned)
# ---------------------------------------------------------------------------

class POARegretLoss(nn.Module):
    """
    Penalise the energy shortfall: how much POA irradiance is lost because
    the model picked a suboptimal angle.

        loss = mean( max(0,  optimal_POA - POA(predicted_angle)) )

    This directly optimises what we care about — energy captured.  The
    gradient tells the model "move the angle in the direction that
    increases irradiance on the panel."

    The clamp(min=0) means the model is never penalised for *exceeding*
    the precomputed optimum (which can happen due to interpolation noise).

    Parameters
    ----------
    angle_grid : 1-D array-like
        The grid of angles (in degrees) at which POA was precomputed.
        Must match the "poa_curve" tensor returned by the dataset.
    """

    def __init__(self, angle_grid):
        super().__init__()
        self.register_buffer(
            "angle_grid", torch.as_tensor(angle_grid, dtype=torch.float32)
        )

    def forward(self, pred_angle: torch.Tensor, batch: dict) -> torch.Tensor:
        device = pred_angle.device
        pred_poa = interp_poa(
            pred_angle, self.angle_grid.to(device),
            batch["poa_curve"].to(device),
        )
        optimal_poa = batch["optimal_poa"].to(device)
        regret = (optimal_poa - pred_poa).clamp(min=0)
        return regret.mean()


# ---------------------------------------------------------------------------
# Loss 3: Action Classification
# ---------------------------------------------------------------------------

class ActionClassLoss(nn.Module):
    """
    Cross-entropy over three discrete actions:
        0 = track the sun  (use astronomical angle)
        1 = go horizontal  (β ≈ 0°)
        2 = intermediate   (optimal angle differs from both)

    Why classification?
        The insight from Marcos et al. and Muñoz et al. is that the decision
        that matters most is *binary*: should the panel track or go flat?
        The continuous angle during tracking is already well-solved by
        astronomical calculation.  The camera's value-add is detecting when
        to *stop* tracking.  Classification directly targets this decision.

    The model must output 3 logits (not 1 scalar) when using this loss.
    The batch must include batch["action_class"] (int64 labels 0/1/2).
    """

    def forward(self, pred_logits: torch.Tensor, batch: dict) -> torch.Tensor:
        return F.cross_entropy(
            pred_logits, batch["action_class"].to(pred_logits.device)
        )


# ---------------------------------------------------------------------------
# Loss 4: Horizon Regret  (cumulative energy over a time window)
# ---------------------------------------------------------------------------

class HorizonRegretLoss(nn.Module):
    """
    Minimise cumulative energy regret over a rolling time window.

        loss = mean over windows of  Σ_t  max(0, optimal_POA_t - POA(pred_t))

    Why a horizon?
        Per-timestep losses treat each 10-minute interval independently.
        But in practice, a tracker controller commits to an angle that is
        held for some period.  A single bad decision early in a cloud event
        compounds over the next hour.  The horizon loss captures this by
        penalising the *total* energy shortfall over H consecutive steps,
        encouraging the model to be *consistently* good rather than just
        correct on average.

    Implementation note — efficient windowed sum
        We avoid explicit Python loops over windows.  Instead:
        1. Compute per-timestep regret for the full (sequential) batch.
        2. Use a cumulative-sum trick to get windowed totals in O(B) time:
               window_sum[i] = cumsum[i + H] - cumsum[i]
        3. Average over all windows.

    Parameters
    ----------
    angle_grid : 1-D array-like
        Same grid used by POARegretLoss.
    horizon : int
        Number of consecutive timesteps in each window.
        Default 6 → 6 × 10 min = 1 hour.
    """

    def __init__(self, angle_grid, horizon: int = 6):
        super().__init__()
        self.horizon = horizon
        self.register_buffer(
            "angle_grid", torch.as_tensor(angle_grid, dtype=torch.float32)
        )

    def forward(self, pred_angle: torch.Tensor, batch: dict) -> torch.Tensor:
        device = pred_angle.device
        pred_poa = interp_poa(
            pred_angle, self.angle_grid.to(device),
            batch["poa_curve"].to(device),
        )
        optimal_poa = batch["optimal_poa"].to(device)

        # Per-timestep regret
        regret = (optimal_poa - pred_poa).clamp(min=0)     # (B,)

        H = self.horizon
        if regret.shape[0] < H:
            # Batch smaller than horizon — fall back to simple mean
            return regret.mean()

        # Windowed sum via cumsum (no Python loop over windows)
        cumsum = regret.cumsum(0)                            # (B,)
        # window_sum[i] = sum of regret[i : i+H]
        #               = cumsum[i+H-1] - cumsum[i-1]   (with cumsum[-1] = 0)
        padded = F.pad(cumsum, (1, 0))                       # (B+1,)
        window_sums = padded[H:] - padded[:-H]               # (B - H + 1,)

        return window_sums.mean()

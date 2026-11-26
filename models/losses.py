"""Loss functions for training the change-detection models."""
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).reshape(logits.size(0), -1)
        targets = targets.reshape(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2 * intersection + self.eps) / (union + self.eps)
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """
    Combined pixel-wise BCE + region-overlap Dice loss.
    Landslide pixels are typically a small minority of each patch, so Dice
    (which directly rewards mask overlap regardless of class balance)
    complements plain BCE and helps counter that imbalance.
    """

    def __init__(self, bce_weight=0.5, pos_weight=None):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce_weight * self.bce(logits, targets) + (1 - self.bce_weight) * self.dice(logits, targets)


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=4.0 / 3.0, eps=1e-7):
        """
        Alpha controls penalty for false negatives.
        Beta controls penalty for false positives.
        Gamma > 1 focuses on harder examples.
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).reshape(logits.size(0), -1)
        targets = targets.reshape(targets.size(0), -1)
        
        true_pos = (probs * targets).sum(dim=1)
        false_neg = ((1 - probs) * targets).sum(dim=1)
        false_pos = (probs * (1 - targets)).sum(dim=1)
        
        tversky = (true_pos + self.eps) / (true_pos + self.alpha * false_neg + self.beta * false_pos + self.eps)
        focal_tversky = (1 - tversky) ** self.gamma
        return focal_tversky.mean()


import torch.nn.functional as F

class BoundaryAwareLoss(nn.Module):
    def __init__(self, base_loss_fn, lambda_boundary=0.5):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.lambda_boundary = lambda_boundary

    def extract_boundaries(self, mask):
        # Mask shape: [B, 1, H, W]
        dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        eroded = 1 - F.max_pool2d(1 - mask, kernel_size=3, stride=1, padding=1)
        return dilated - eroded

    def forward(self, logits, targets):
        base_loss = self.base_loss_fn(logits, targets)
        
        with torch.no_grad():
            target_boundaries = self.extract_boundaries(targets)
            
        pred_probs = torch.sigmoid(logits)
        pred_boundaries = self.extract_boundaries(pred_probs)
        
        boundary_loss = F.mse_loss(pred_boundaries, target_boundaries)
        
        return base_loss + self.lambda_boundary * boundary_loss


def get_loss_function(loss_type="bce_dice", pos_weight=None, lambda_boundary=0.5):
    """Factory to retrieve configured loss dynamically."""
    if loss_type == "bce_dice":
        return BCEDiceLoss(pos_weight=pos_weight)
    elif loss_type == "focal_tversky":
        return FocalTverskyLoss()
    elif loss_type == "boundary_aware":
        base_loss = BCEDiceLoss(pos_weight=pos_weight)
        return BoundaryAwareLoss(base_loss_fn=base_loss, lambda_boundary=lambda_boundary)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def coral_loss(source, target):
    """
    CORAL (CORrelation ALignment) loss for lightweight domain adaptation.
    source: [B, C, H, W] feature map from source domain (e.g. Kodagu)
    target: [B, C, H, W] feature map from target domain (e.g. Wayanad)
    """
    # Flatten spatial dimensions
    source = source.view(source.size(0), source.size(1), -1) # [B, C, H*W]
    target = target.view(target.size(0), target.size(1), -1)
    
    # Average over spatial dimensions to get [B, C]
    source = source.mean(dim=2)
    target = target.mean(dim=2)
    
    d = source.size(1)

    # Source covariance
    source_c = source - torch.mean(source, dim=0, keepdim=True)
    source_c = torch.mm(source_c.t(), source_c) / (source.size(0) - 1 + 1e-6)

    # Target covariance
    target_c = target - torch.mean(target, dim=0, keepdim=True)
    target_c = torch.mm(target_c.t(), target_c) / (target.size(0) - 1 + 1e-6)

    loss = torch.sum(torch.mul((source_c - target_c), (source_c - target_c)))
    loss = loss / (4 * d * d)
    
    return loss


# ============================================================================
# v2 losses: every loss takes (logits, target, valid) where `valid` is a 0/1
# float mask (0 = no-data / IGNORE pixel). Ignored pixels never contribute.
# ============================================================================

class MaskedBCEDiceLoss(nn.Module):
    """BCE + soft Dice computed over valid pixels only (Dice is batch-global)."""

    def __init__(self, bce_weight=0.5, pos_weight=None, eps=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.pos_weight = pos_weight
        self.eps = eps

    def forward(self, logits, target, valid):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=self.pos_weight)
        bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
        p = torch.sigmoid(logits) * valid
        t = target * valid
        dice = 1 - (2 * (p * t).sum() + self.eps) / (p.sum() + t.sum() + self.eps)
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


class NNPULoss(nn.Module):
    """
    Non-negative positive-unlabelled risk (Kiryo et al., NeurIPS 2017) at pixel level.

    Inventory pixels are POSITIVE; every other valid pixel is UNLABELLED (it may be
    an unmapped landslide), not negative. `prior` = expected true landslide
    fraction among valid pixels (>= the labelled fraction when the inventory is
    incomplete).  R = pi*E_P[l(f,+1)] + max(0, E_U[l(f,-1)] - pi*E_P[l(f,-1)]).
    With `dice_weight` > 0 a soft-Dice term on the labelled positives is added
    to keep masks compact.
    """

    def __init__(self, prior, beta=0.0, dice_weight=0.0):
        super().__init__()
        self.prior = float(prior)
        self.beta = beta
        self.dice_weight = dice_weight

    def forward(self, logits, target, valid):
        pos = (target > 0.5).float() * valid
        unl = (target <= 0.5).float() * valid
        n_p = pos.sum()
        n_u = unl.sum().clamp_min(1.0)
        l_pos = F.softplus(-logits)  # loss of predicting +1  (= BCE with target 1)
        l_neg = F.softplus(logits)   # loss of predicting -1  (= BCE with target 0)
        if n_p < 1:
            return (l_neg * unl).sum() / n_u
        r_p_pos = (l_pos * pos).sum() / n_p
        r_p_neg = (l_neg * pos).sum() / n_p
        r_u_neg = (l_neg * unl).sum() / n_u
        neg_risk = r_u_neg - self.prior * r_p_neg
        if neg_risk < -self.beta:
            # nnPU step (Kiryo et al. 2017, Alg. 1, gamma=1): when the estimated
            # negative risk goes below -beta, descend on -neg_risk only, which
            # pushes it back up instead of letting the model overfit unlabelled pixels.
            loss = -neg_risk
        else:
            loss = self.prior * r_p_pos + neg_risk
        if self.dice_weight > 0:
            p = torch.sigmoid(logits) * valid
            dice = 1 - (2 * (p * pos).sum() + 1.0) / (p.sum() + n_p + 1.0)
            loss = loss + self.dice_weight * dice
        return loss


def build_loss_v2(name, pos_weight=None, pu_prior=None, dice_weight=0.5):
    if name == "bce_dice":
        return MaskedBCEDiceLoss(pos_weight=pos_weight)
    if name == "nnpu":
        if pu_prior is None:
            raise ValueError("nnpu needs --pu_prior")
        return NNPULoss(prior=pu_prior, dice_weight=dice_weight)
    raise ValueError(f"unknown v2 loss {name}")

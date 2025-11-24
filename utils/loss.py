#loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice + optional Focal + optional IoU regression loss.
    """
    def __init__(self, bce_weight=0.0, dice_weight=1.0, focal_weight=20.0,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, pred_masks, gt_masks, iou_predictions=None, gt_ious=None):
        """
        Args:
            pred_masks: (B, N, H, W)
            gt_masks: (B, 1, H, W)
        """
        # Expand GT to match number of predictions
        gt_masks_expanded = gt_masks.expand_as(pred_masks)

        # BCE
        bce_loss = F.binary_cross_entropy_with_logits(
            pred_masks, gt_masks_expanded, reduction='mean'
        )

        # Dice
        dice_loss = self.dice_loss(pred_masks, gt_masks_expanded)

        # Focal (optional)
        if self.focal_weight > 0:
            focal_value = self.focal_loss(pred_masks, gt_masks_expanded)
        else:
            focal_value = torch.tensor(0.0, device=pred_masks.device)

        # IoU regression loss (optional)
        if iou_predictions is not None and gt_ious is not None:
            iou_loss = F.mse_loss(iou_predictions, gt_ious)
        else:
            iou_loss = torch.tensor(0.0, device=pred_masks.device)

        # Combine
        total_loss = (
            self.bce_weight  * bce_loss +
            self.dice_weight * dice_loss +
            self.focal_weight * focal_value +
            iou_loss
        )

        # Return float values for logging
        return total_loss, {
            'bce': float(bce_loss),
            'dice': float(dice_loss),
            'focal': float(focal_value),
            'iou': float(iou_loss),
            'total': float(total_loss)
        }

    # --------------------------
    # Dice Loss
    # --------------------------
    def dice_loss(self, pred, target, smooth=1.0):
        pred = torch.sigmoid(pred)

        B = pred.shape[0]
        pred = pred.view(B, -1)
        target = target.view(B, -1)

        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)

        dice = (2 * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()

    # --------------------------
    # Focal Loss
    # --------------------------
    def focal_loss(self, pred, target):
        pred_sigmoid = torch.sigmoid(pred)
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')

        p_t = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        alpha_t = self.focal_alpha * target + (1 - self.focal_alpha) * (1 - target)

        focal_term = alpha_t * (1 - p_t) ** self.focal_gamma
        return (focal_term * ce_loss).mean()

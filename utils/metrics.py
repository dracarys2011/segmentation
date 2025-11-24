#metrics.py
import torch
import numpy as np


def _prepare_masks(pred_mask, gt_mask):
    """Ensures both masks are 4D and binarizes the prediction."""
    if pred_mask.dim() == 3:
        pred_mask = pred_mask.unsqueeze(1)
    if gt_mask.dim() == 3:
        gt_mask = gt_mask.unsqueeze(1)

    # Convert logits → probability → binary mask
    if pred_mask.dtype != torch.float32:
        pred_mask = pred_mask.float()

    pred_prob = torch.sigmoid(pred_mask)
    pred_bin = (pred_prob > 0.5).float()

    gt_bin = (gt_mask > 0.5).float()

    return pred_bin, gt_bin


def compute_iou(pred_mask, gt_mask):
    pred_bin, gt_bin = _prepare_masks(pred_mask, gt_mask)

    intersection = (pred_bin * gt_bin).sum(dim=(2, 3))
    union = pred_bin.sum(dim=(2, 3)) + gt_bin.sum(dim=(2, 3)) - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return float(iou.mean())


def compute_dice(pred_mask, gt_mask):
    pred_bin, gt_bin = _prepare_masks(pred_mask, gt_mask)

    intersection = (pred_bin * gt_bin).sum(dim=(2, 3))
    dice = (2 * intersection + 1e-6) / (
        pred_bin.sum(dim=(2, 3)) + gt_bin.sum(dim=(2, 3)) + 1e-6
    )

    return float(dice.mean())


def compute_accuracy(pred_mask, gt_mask):
    pred_bin, gt_bin = _prepare_masks(pred_mask, gt_mask)

    correct = (pred_bin == gt_bin).float().sum(dim=(2, 3))
    total = gt_bin.shape[2] * gt_bin.shape[3]

    acc = correct / total
    return float(acc.mean())


def compute_metrics(pred_mask, gt_mask):
    return {
        'iou': compute_iou(pred_mask, gt_mask),
        'dice': compute_dice(pred_mask, gt_mask),
        'accuracy': compute_accuracy(pred_mask, gt_mask)
    }

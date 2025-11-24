# imis_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Union
from .image_encoder import ImageEncoder
from .prompt_encoder import PromptEncoder
from .mask_decoder import MaskDecoder

class IMISNet(nn.Module):
    """
    Interactive Medical Image Segmentation Network (IMIS-Net)
    
    Implements the full IMed-361M architecture with support for multimodal prompts:
    - Point clicks (positive/negative)
    - Bounding boxes
    - Text prompts (organ/disease descriptions)
    - Previous mask predictions
    - Any combination of the above
    
    The network uses a three-stage architecture:
    1. Image Encoder (ViT): Extracts dense visual features
    2. Prompt Encoder: Encodes multimodal user interactions
    3. Mask Decoder: Generates segmentation masks with iterative refinement
    
    Reference: IMed-361M paper (arXiv)
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object with network hyperparameters
        """
        super().__init__()
        self.config = config

        # Three main components
        self.image_encoder = ImageEncoder(config)
        self.prompt_encoder = PromptEncoder(config)
        self.mask_decoder = MaskDecoder(config)

        # Threshold for binarizing mask predictions
        self.mask_threshold = 0.0

    def forward(
        self, 
        images: torch.Tensor, 
        prompts: Dict[str, Optional[Union[torch.Tensor, List, Dict]]], 
        iterative: bool = True
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Forward pass with full multimodal prompt support.
        
        Args:
            images: (B, 3, H, W) input medical images
            prompts: Dictionary containing any combination of:
                - 'points': dict with 'coords' (B, N, 2) and 'labels' (B, N)
                  where label=1 for foreground, label=0 for background
                - 'boxes': (B, 4) bounding boxes in xyxy format
                - 'text': list of text descriptions (length B) or (B, text_len) token IDs
                  e.g., ["liver", "tumor in right lobe", ...]
                - 'prev_masks': (B, 1, H, W) masks from previous iteration
            iterative: If True, use K-step iterative refinement (default).
                      If False, single-pass prediction.
                      
        Returns:
            masks: List of (B, num_mask_tokens, H, W) tensors, one per iteration
                  Length = K if iterative=True, else length = 1
            iou_predictions: List of (B, num_mask_tokens) quality scores per iteration
                            
        Example:
            >>> images = torch.randn(2, 3, 1024, 1024)
            >>> prompts = {
            ...     'points': {'coords': torch.tensor([[[512, 512]]]), 'labels': torch.tensor([[1]])},
            ...     'text': ['liver', 'kidney']
            ... }
            >>> masks, ious = model(images, prompts, iterative=True)
            >>> best_mask = masks[-1]  # Use final iteration
        """
        # Step 1: Encode image with ViT backbone
        image_embeddings = self.image_encoder(images)

        # Step 2: Get positional encoding for spatial awareness
        image_pe = self.prompt_encoder.get_dense_pe().to(images.device)

        # Step 3: Extract all prompt modalities from input dictionary
        points = prompts.get('points')
        boxes = prompts.get('boxes')
        text_prompts = prompts.get('text')  # ← Extract text prompts
        prev_masks = prompts.get('prev_masks')

        # Step 4: Choose inference mode
        if iterative:
            # Iterative refinement mode (K iterations as described in paper)
            # Each iteration uses the previous best mask as additional input
            masks, iou_preds = self.mask_decoder.predict_masks_iterative(
                image_embeddings=image_embeddings,
                image_pe=image_pe,
                prompt_encoder=self.prompt_encoder,
                points=points,
                boxes=boxes,
                text=text_prompts,  # ← Pass text to iterative decoder
                prev_masks=prev_masks
            )
        else:
            # Single-pass mode (no refinement)
            sparse_emb, dense_emb = self.prompt_encoder(
                points=points,
                boxes=boxes,
                masks=prev_masks,
                text=text_prompts  # ← Pass text to prompt encoder
            )

            masks, iou_preds = self.mask_decoder(
                image_embeddings, image_pe, sparse_emb, dense_emb
            )

            # Wrap in list for consistent output format
            masks = [masks]
            iou_preds = [iou_preds]

        return masks, iou_preds

    def postprocess_masks(
        self, 
        masks: torch.Tensor, 
        original_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Resize masks to match original image dimensions.
        
        Args:
            masks: (B, C, H, W) predicted masks at encoder resolution
            original_size: (H_orig, W_orig) target size tuple
            
        Returns:
            masks: (B, C, H_orig, W_orig) upsampled masks
            
        Note:
            Uses bilinear interpolation for smooth boundaries.
        """
        masks = F.interpolate(
            masks,
            size=original_size,
            mode='bilinear',
            align_corners=False
        )
        return masks

    def get_best_mask(
        self, 
        masks: torch.Tensor, 
        iou_predictions: torch.Tensor
    ) -> torch.Tensor:
        """
        Select the highest-quality mask from multiple predictions.
        
        Args:
            masks: (B, num_mask_tokens, H, W) multiple mask predictions
            iou_predictions: (B, num_mask_tokens) quality scores
            
        Returns:
            best_masks: (B, 1, H, W) selected best masks
            
        Example:
            >>> masks, ious = model(images, prompts)
            >>> final_masks = model.get_best_mask(masks[-1], ious[-1])
        """
        # Select mask with highest predicted IoU per batch element
        best_idx = torch.argmax(iou_predictions, dim=1)  # (B,)
        batch_size = masks.shape[0]
        
        # Advanced indexing to gather best masks
        best_masks = masks[
            torch.arange(batch_size, device=masks.device),
            best_idx
        ].unsqueeze(1)  # (B, 1, H, W)
        
        return best_masks

    def apply_threshold(
        self, 
        masks: torch.Tensor, 
        threshold: Optional[float] = None
    ) -> torch.Tensor:
        """
        Binarize continuous mask predictions.
        
        Args:
            masks: (B, C, H, W) float masks in range [-inf, inf] (logits)
            threshold: Binarization threshold (default: self.mask_threshold = 0.0)
            
        Returns:
            binary_masks: (B, C, H, W) boolean masks
            
        Note:
            Mask decoder outputs raw logits. Positive values indicate foreground.
        """
        if threshold is None:
            threshold = self.mask_threshold
        
        return masks > threshold

    def predict(
        self,
        images: torch.Tensor,
        prompts: Dict[str, Optional[Union[torch.Tensor, List, Dict]]],
        original_size: Optional[Tuple[int, int]] = None,
        return_logits: bool = False
    ) -> torch.Tensor:
        """
        End-to-end prediction pipeline with postprocessing.
        
        Args:
            images: (B, 3, H, W) input images
            prompts: Multimodal prompt dictionary
            original_size: Target size for output masks (if None, use input size)
            return_logits: If True, return raw logits; if False, return binary masks
            
        Returns:
            masks: (B, 1, H_out, W_out) final segmentation masks
            
        Example:
            >>> images = load_images(paths)
            >>> prompts = {'text': ['liver'], 'points': {...}}
            >>> masks = model.predict(images, prompts, original_size=(512, 512))
        """
        # Run forward pass with iterative refinement
        masks_list, iou_list = self.forward(images, prompts, iterative=True)
        
        # Use final iteration's predictions
        final_masks = masks_list[-1]  # (B, num_mask_tokens, H, W)
        final_ious = iou_list[-1]     # (B, num_mask_tokens)
        
        # Select best mask per image
        best_masks = self.get_best_mask(final_masks, final_ious)  # (B, 1, H, W)
        
        # Resize to target size if specified
        if original_size is not None:
            best_masks = self.postprocess_masks(best_masks, original_size)
        
        # Binarize unless raw logits requested
        if not return_logits:
            best_masks = self.apply_threshold(best_masks)
        
        return best_masks
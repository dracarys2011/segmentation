#prompt_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List, Union
import math


class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies with sin/cos.
    """
    
    def __init__(self, num_pos_feats: int = 64, scale: float = 1.0):
        super().__init__()
        
        assert num_pos_feats > 0, "num_pos_feats must be positive"
        
        self.num_pos_feats = num_pos_feats
        self.scale = float(scale) if scale is not None and scale > 0 else 1.0

        proj_matrix = torch.zeros(2, num_pos_feats)
        self.register_buffer("proj_matrix", proj_matrix, persistent=False)
        
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.proj_matrix.normal_(mean=0.0, std=self.scale)

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        orig_dtype = coords.dtype
        coords = coords.to(self.proj_matrix.dtype)
        
        x = torch.matmul(coords, self.proj_matrix.to(coords.device))
        x = 2.0 * math.pi * x
        
        pe = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        
        return pe.to(orig_dtype)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self._pe_encoding(coords)


class CLIPTextEncoder(nn.Module):
    """
    Simplified CLIP-style text encoder for category-based prompts.
    
    Template: "A segmentation area of a [category]"
    """
    
    def __init__(self, embed_dim: int = 512, vocab_size: int = 49408, 
                 max_seq_len: int = 77, num_layers: int = 6, num_heads: int = 8):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_embedding = nn.Parameter(
            torch.zeros(max_seq_len, embed_dim)
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.ln_final = nn.LayerNorm(embed_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
    
    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        B, seq_len = text_tokens.shape
        
        x = self.token_embedding(text_tokens)
        x = x + self.positional_embedding[:seq_len, :]
        
        x = self.transformer(x)
        x = self.ln_final(x)
        
        x = x[:, -1, :]
        
        return x


class PromptEncoder(nn.Module):
    """
    Encodes various prompt types into embeddings for the mask decoder.
    
    FIXED: Mask downscaling now correctly matches image encoder output dimensions
    For 512x512 images with patch_size=16: 512/16 = 32x32 patches
    """
    
    def __init__(self, config):
        
        super().__init__()
        self.config = config
        self.embed_dim = int(config.prompt_embed_dim)
        
        # Calculate patch-level dimensions
        self.img_size = config.img_size
        self.patch_size = config.patch_size
        self.input_image_size = (
            config.img_size // config.patch_size,
            config.img_size // config.patch_size
        )
        # For 512x512 with patch_size=16: input_image_size = (32, 32)
        
        self.use_text_encoder = getattr(config, 'use_text_encoder', False)

        assert (self.embed_dim % 2) == 0, \
            f"embed_dim ({self.embed_dim}) must be even for sin/cos positional encoding"

        # Point embeddings
        self.point_embeddings = nn.ModuleList([
            nn.Embedding(1, self.embed_dim) for _ in range(2)
        ])
        
        self.not_a_point_embed = nn.Embedding(1, self.embed_dim)

        # FIXED: Mask downscaling network
        # Input: (B, 1, 512, 512) - original image resolution
        # Output: (B, embed_dim, 32, 32) - matching image encoder patches
        # 512 -> 128 (stride 4) -> 32 (stride 4) = total downsampling of 16x
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, self.embed_dim // 4, kernel_size=2, stride=2),  # 512 -> 256
            nn.GELU(),
            nn.Conv2d(self.embed_dim // 4, self.embed_dim // 2, kernel_size=2, stride=2),  # 256 -> 128
            nn.GELU(),
            nn.Conv2d(self.embed_dim // 2, self.embed_dim, kernel_size=2, stride=2),  # 128 -> 64
            nn.GELU(),
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2),  # 64 -> 32
            nn.GELU(),
        )

        self.no_mask_embed = nn.Embedding(1, self.embed_dim)

        self.pe_layer = PositionEmbeddingRandom(
            num_pos_feats=self.embed_dim // 2,
            scale=1.0
        )
        
        # Text encoder
        if self.use_text_encoder:
            text_embed_dim = getattr(config, 'text_embed_dim', 512)
            
            self.text_encoder = CLIPTextEncoder(
                embed_dim=text_embed_dim,
                vocab_size=getattr(config, 'vocab_size', 49408),
                max_seq_len=getattr(config, 'max_seq_len', 77),
                num_layers=getattr(config, 'text_num_layers', 6),
                num_heads=getattr(config, 'text_num_heads', 8)
            )
            
            self.text_projection = nn.Linear(text_embed_dim, self.embed_dim)
        
        self._coord_norm_cache = None
        
        self._init_weights()
    
    def _init_weights(self):
        for emb in self.point_embeddings:
            nn.init.normal_(emb.weight, std=0.02)
        nn.init.normal_(self.not_a_point_embed.weight, std=0.02)
        nn.init.normal_(self.no_mask_embed.weight, std=0.02)
        
        if self.use_text_encoder:
            nn.init.normal_(self.text_projection.weight, std=0.02)
            if self.text_projection.bias is not None:
                nn.init.zeros_(self.text_projection.bias)

    def _normalize_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Normalize coordinates from pixel space to [0, 1]"""
        h, w = self.input_image_size
        device = coords.device
        dtype = coords.dtype
        
        if (self._coord_norm_cache is None or 
            self._coord_norm_cache.device != device or
            self._coord_norm_cache.dtype != dtype):
            self._coord_norm_cache = torch.tensor(
                [w, h], 
                dtype=dtype, 
                device=device
            )
        
        return coords / self._coord_norm_cache

    def _embed_points(
        self, 
        points: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Embed point prompts with positional encoding"""
        if points is None or labels is None:
            return None

        B, N, _ = points.shape
        device = points.device

        pts = points + 0.5
        pts = self._normalize_coords(pts)

        point_pe = self.pe_layer(pts)

        pad_mask = (labels == -1)
        pad_mask_unsq = pad_mask.unsqueeze(-1)
        
        not_a_point = self.not_a_point_embed.weight.view(1, 1, self.embed_dim)
        point_pe = torch.where(
            pad_mask_unsq, 
            not_a_point.to(device), 
            point_pe
        )

        for idx in range(len(self.point_embeddings)):
            label_mask = (labels == idx).unsqueeze(-1).to(dtype=point_pe.dtype)
            learned_emb = self.point_embeddings[idx].weight.view(1, 1, self.embed_dim)
            point_pe = point_pe + label_mask * learned_emb.to(device)

        return point_pe

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """Embed box prompts as two corner points"""
        if boxes is None:
            return None

        B = boxes.shape[0]
        device = boxes.device

        boxes = boxes + 0.5
        coords = boxes.view(B, 2, 2)

        coords = self._normalize_coords(coords)

        corner_pe = self.pe_layer(coords)

        emb0 = self.point_embeddings[0].weight.view(1, 1, self.embed_dim)
        emb1 = self.point_embeddings[1].weight.view(1, 1, self.embed_dim)
        
        corner_pe = corner_pe + emb0.to(device)
        corner_pe[:, 1, :] = corner_pe[:, 1, :] + emb1.to(device)

        return corner_pe

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """
        Embed mask prompts using convolutional downscaling.
        
        FIXED: Now correctly downsamples to match image encoder output
        Input: (B, 1, 512, 512)
        Output: (B, embed_dim, 32, 32)
        """
        if masks is None:
            return None
        
        # Debug: print shapes
        dense_emb = self.mask_downscaling(masks)
        
        # Verify output matches expected size
        expected_h, expected_w = self.input_image_size
        if dense_emb.shape[2] != expected_h or dense_emb.shape[3] != expected_w:
            # If mismatch, resize to correct dimensions
            dense_emb = F.interpolate(
                dense_emb,
                size=(expected_h, expected_w),
                mode='bilinear',
                align_corners=False
            )
        
        return dense_emb
    
    def _embed_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """Embed text prompts using CLIP text encoder"""
        if not self.use_text_encoder:
            raise RuntimeError(
                "Text encoder not enabled. Set use_text_encoder=True in config."
            )
        
        if text_tokens is None:
            return None
        
        text_features = self.text_encoder(text_tokens)
        text_emb = self.text_projection(text_features)
        text_emb = text_emb.unsqueeze(1)
        
        return text_emb

    def get_dense_pe(self):
        """Generate positional encoding for image encoder dimensions"""
        H_p, W_p = self.input_image_size
        
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, H_p, device=next(self.parameters()).device),
            torch.linspace(0, 1, W_p, device=next(self.parameters()).device),
            indexing='ij'
        )
        
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        
        pe = self.pe_layer(grid)
        pe = pe.permute(0, 3, 1, 2)
        
        return pe

    def forward(
        self, 
        points: Optional[Dict[str, torch.Tensor]] = None,
        boxes: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Encode prompts into sparse and dense embeddings.
        
        Returns:
            sparse_embeddings: (B, N_total, embed_dim) or None
            dense_embeddings: (B, embed_dim, H_p, W_p) where H_p=W_p=32 for 512x512 images
        """
        sparse_list = []
        B = None
        device = None

        # Process point prompts
        if points is not None:
            if not isinstance(points, dict):
                raise TypeError("points must be a dict with 'coords' and 'labels' keys")
            
            pts = points.get('coords')
            labs = points.get('labels')
            
            if pts is None or labs is None:
                raise ValueError(
                    "points dict must contain both 'coords' and 'labels' keys"
                )
            
            if pts.shape[-1] != 2:
                raise ValueError(f"Point coords must have shape (..., 2), got {pts.shape}")
            if pts.shape[:-1] != labs.shape:
                raise ValueError(
                    f"Point coords {pts.shape[:-1]} and labels {labs.shape} "
                    f"must have matching dimensions"
                )
            
            point_emb = self._embed_points(pts, labs)
            sparse_list.append(point_emb)
            B = pts.shape[0]
            device = pts.device

        # Process box prompts
        if boxes is not None:
            if boxes.shape[-1] != 4:
                raise ValueError(f"Boxes must have shape (B, 4), got {boxes.shape}")
            
            box_emb = self._embed_boxes(boxes)
            sparse_list.append(box_emb)
            
            if B is None:
                B = boxes.shape[0]
                device = boxes.device
            elif B != boxes.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: points have B={B}, boxes have B={boxes.shape[0]}"
                )
        
        # Process text prompts
        if text is not None:
            if not self.use_text_encoder:
                raise RuntimeError(
                    "Text prompts provided but text encoder not enabled."
                )
            
            text_emb = self._embed_text(text)
            sparse_list.append(text_emb)
            
            if B is None:
                B = text.shape[0]
                device = text.device
            elif B != text.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: prompts have B={B}, text has B={text.shape[0]}"
                )

        # Concatenate sparse embeddings
        if len(sparse_list) > 0:
            sparse_embeddings = torch.cat(sparse_list, dim=1)
        else:
            sparse_embeddings = None

        # Process mask prompts (dense embeddings)
        if masks is not None:
            if B is None:
                B = masks.shape[0]
                device = masks.device
            elif B != masks.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: prompts have B={B}, masks have B={masks.shape[0]}"
                )
            
            dense_embeddings = self._embed_masks(masks)
        else:
            # No mask provided: use broadcasted no_mask_embed
            if B is None:
                raise ValueError(
                    "At least one of points, boxes, masks, or text must be provided"
                )
            
            H_p, W_p = self.input_image_size
            
            no_mask = self.no_mask_embed.weight.view(1, self.embed_dim, 1, 1)
            
            if device is not None:
                no_mask = no_mask.to(device)
            
            dense_embeddings = no_mask.expand(B, -1, H_p, W_p).contiguous()

        return sparse_embeddings, dense_embeddings
#image_encoder.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange
from torch.utils.checkpoint import checkpoint


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding using strided convolution.
    
    Converts image (B, C, H, W) -> patches (B, embed_dim, H/patch_size, W/patch_size)
    This is more efficient than reshaping and uses learnable projection.
    """
    def __init__(self, img_size=512, patch_size=16, in_chans=3, embed_dim=384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Strided conv acts as linear projection of flattened patches
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input images
        Returns:
            (B, embed_dim, H/patch_size, W/patch_size)
        """
        x = self.proj(x)
        return x


class ImageEncoder(nn.Module):
    """
    Vision Transformer-based Image Encoder for dense feature extraction.
    
    Architecture:
    1. Patch Embedding: Divide image into patches via conv
    2. Positional Encoding: Add learnable 2D position info
    3. Transformer Blocks: Self-attention for global context
    4. Neck: Refine features with conv layers
    
    Input:  (B, 3, H, W) RGB images
    Output: (B, out_chans, H/patch_size, W/patch_size) dense features
    
    Features:
    - Supports variable input sizes via pos embed interpolation
    - Optional gradient checkpointing for memory efficiency
    - Comprehensive weight initialization
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object with attributes:
                - img_size: Expected input image size (for pos embed init)
                - patch_size: Size of each patch (e.g., 16)
                - in_chans: Input channels (3 for RGB)
                - embed_dim: Transformer embedding dimension
                - num_heads: Number of attention heads
                - mlp_ratio: MLP hidden dim ratio
                - depth: Number of transformer blocks
                - out_chans: Output feature channels
                - use_gradient_checkpointing: Whether to use gradient checkpointing
        """
        super().__init__()
        self.config = config
        self.use_gradient_checkpointing = getattr(
            config, "use_gradient_checkpointing", False
        )

        # 1. Patch Embedding Layer
        self.patch_embed = PatchEmbed(
            img_size=config.img_size,
            patch_size=config.patch_size,
            in_chans=config.in_chans,
            embed_dim=config.embed_dim
        )

        num_patches = self.patch_embed.num_patches
        self.num_patches = num_patches

        # 2. Learnable Positional Embeddings
        # Initialized for config.img_size, but can be interpolated for other sizes
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, config.embed_dim)
        )

        # 3. Transformer Blocks (using timm's pre-built blocks)
        self.blocks = nn.ModuleList([
            timm.models.vision_transformer.Block(
                dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                qkv_bias=True,  # Include bias in Q, K, V projections
                norm_layer=nn.LayerNorm
            )
            for _ in range(config.depth)
        ])

        # 4. Final LayerNorm (applied to tokens before reshaping)
        self.norm = nn.LayerNorm(config.embed_dim)

        # Store expected patch grid dimensions (for reference)
        self.H_p = config.img_size // config.patch_size
        self.W_p = config.img_size // config.patch_size

        # 5. Neck: Refine features with conv layers
        # Using BatchNorm2d (not LayerNorm with fixed dims) for flexibility
        self._init_neck(config)

        # 6. Initialize all weights
        self.apply(self._init_weights)

    def _init_neck(self, config):
        """
        Neck layers to refine transformer features.
        
        Using BatchNorm2d instead of LayerNorm because:
        - Works with any spatial dimensions (no hardcoded H, W)
        - Standard practice for CNN layers
        - Better for spatial feature processing
        """
        self.neck = nn.Sequential(
            # 1x1 conv to adjust channels
            nn.Conv2d(
                config.embed_dim, config.out_chans,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(config.out_chans),
            nn.ReLU(inplace=True),
            
            # 3x3 conv for spatial refinement
            nn.Conv2d(
                config.out_chans, config.out_chans,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(config.out_chans)
        )

    def _init_weights(self, m):
        """
        Comprehensive weight initialization following best practices.
        
        - Linear: Truncated normal (ViT standard)
        - Conv2d: Kaiming normal (ResNet standard)
        - LayerNorm/BatchNorm: Constant init (standard)
        """
        if isinstance(m, nn.Linear):
            # Try truncated normal (preferred for ViT)
            try:
                nn.init.trunc_normal_(m.weight, std=0.02)
            except AttributeError:
                # Fallback for older PyTorch versions
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
        elif isinstance(m, nn.Conv2d):
            # Kaiming initialization for Conv layers
            nn.init.kaiming_normal_(
                m.weight, mode='fan_out', nonlinearity='relu'
            )
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
                
        elif isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def _interp_pos_embed(self, pos_embed, old_grid, new_grid):
        """
        Interpolate 2D positional embeddings to handle variable input sizes.
        
        This allows the model to work with images of different sizes than
        what it was trained on, which is crucial for:
        - Multi-scale inference
        - Transfer learning
        - Flexible deployment
        
        Args:
            pos_embed: (1, N_old, C) positional embeddings
            old_grid: (H_old, W_old) original grid size
            new_grid: (H_new, W_new) target grid size
            
        Returns:
            (1, H_new * W_new, C) interpolated positional embeddings
        """
        assert pos_embed.ndim == 3, "pos_embed should be (1, N, C)"
        B1, N, C = pos_embed.shape
        H_old, W_old = old_grid
        H_new, W_new = new_grid
        
        # Reshape to spatial format: (1, C, H_old, W_old)
        pos = pos_embed.reshape(1, H_old, W_old, C).permute(0, 3, 1, 2)
        
        # Bicubic interpolation for smooth positional encoding
        pos = F.interpolate(
            pos, size=(H_new, W_new),
            mode='bicubic', align_corners=False
        )
        
        # Reshape back to token format: (1, H_new * W_new, C)
        pos = pos.permute(0, 2, 3, 1).reshape(1, H_new * W_new, C)
        return pos

    def forward(self, x):
        """
        Forward pass of the image encoder.
        
        Args:
            x: (B, C, H, W) input images
               - Can be any size (will interpolate pos embeddings)
               - Typically RGB images with C=3
               
        Returns:
            features: (B, out_chans, H/patch_size, W/patch_size)
                     Dense feature map for downstream tasks
        """
        B, C, H, W = x.shape

        # Step 1: Patch Embedding
        x = self.patch_embed(x)  # (B, embed_dim, H_p, W_p)
        _, _, H_p, W_p = x.shape

        # Step 2: Convert to tokens (flatten spatial dims)
        x = rearrange(x, 'b c h w -> b (h w) c')  # (B, N, embed_dim)

        # Step 3: Add Positional Embeddings (with interpolation if needed)
        if self.pos_embed.shape[1] != x.shape[1]:
            # Input size differs from training size
            # Compute original grid size from pos_embed
            N0 = self.pos_embed.shape[1]
            orig_size = int(math.sqrt(N0))
            
            if orig_size * orig_size != N0:
                raise ValueError(
                    f"pos_embed has {N0} positions, "
                    f"cannot reshape to square grid"
                )
            
            # Interpolate positional embeddings to match current input
            pos = self._interp_pos_embed(
                self.pos_embed,
                old_grid=(orig_size, orig_size),
                new_grid=(H_p, W_p)
            )
        else:
            # Input size matches training size, use directly
            pos = self.pos_embed

        x = x + pos  # (B, N, embed_dim)

        # Step 4: Transformer Blocks (with optional gradient checkpointing)
        for blk in self.blocks:
            if self.use_gradient_checkpointing and self.training:
                # Trade compute for memory (useful for large models)
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        # Step 5: Final normalization
        x = self.norm(x)  # (B, N, embed_dim)

        # Step 6: Reshape back to spatial format
        x = rearrange(x, 'b (h w) c -> b c h w', h=H_p, w=W_p)
        # (B, embed_dim, H_p, W_p)

        # Step 7: Neck refinement
        x = self.neck(x)  # (B, out_chans, H_p, W_p)

        return x
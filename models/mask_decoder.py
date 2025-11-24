# mask_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union

class LayerNorm2d(nn.Module):
    """
    LayerNorm for (B, C, H, W). Normalizes over C,H,W.
    """
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=[1, 2, 3], keepdim=True)
        var = ((x - mean) ** 2).mean(dim=[1, 2, 3], keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias

class MaskDecoder(nn.Module):
    """
    Transformer-based mask decoder with iterative refinement.
    
    This decoder takes image embeddings and prompt embeddings to generate
    segmentation masks. It uses a two-way transformer architecture where:
    - Output tokens (mask/IoU tokens) attend to image features
    - Image features attend back to output tokens
    
    Features:
    - Multiple mask predictions per forward pass
    - IoU prediction for mask quality estimation
    - Iterative refinement capability
    - Hypernetwork-based mask generation
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object with attributes:
                - transformer_dim: Transformer embedding dimension
                - decoder_num_heads: Number of attention heads
                - decoder_depth: Number of transformer blocks
                - mlp_dim: MLP hidden dimension
                - num_mask_tokens: Number of mask predictions per forward pass
                - iou_head_hidden_dim: IoU prediction head hidden dimension
                - iou_head_depth: IoU prediction head depth
                - inter_num: Number of iterative refinement steps
                - img_size: Input image size (for iterative refinement)
                - activation: (optional) Activation function class
        """
        super().__init__()
        self.config = config
        self.transformer_dim = config.transformer_dim
        self.inter_num = config.inter_num
        self.num_mask_tokens = config.num_mask_tokens

        # Get activation with fallback to GELU
        # GELU is preferred over ReLU for transformers (smoother gradients)
        activation = getattr(config, "activation", nn.GELU)

        # Two-way transformer blocks
        # These enable bidirectional attention between output tokens and image features
        self.transformer = nn.ModuleList([
            TwoWayTransformerBlock(
                embedding_dim=config.transformer_dim,
                num_heads=config.decoder_num_heads,
                mlp_dim=config.mlp_dim,
                activation=activation,
            )
            for _ in range(config.decoder_depth)
        ])

        # Final normalization after transformer
        self.norm_final = nn.LayerNorm(config.transformer_dim)

        # Learnable output tokens
        # IoU token: predicts mask quality
        # Mask tokens: one per mask prediction
        self.iou_token = nn.Embedding(1, config.transformer_dim)
        self.mask_tokens = nn.Embedding(
            config.num_mask_tokens, 
            config.transformer_dim
        )

        # Upsampling network: increases spatial resolution for fine-grained masks
        # Goes from (H/patch_size, W/patch_size) to (H*4/patch_size, W*4/patch_size)
        # Using ConvTranspose2d for learnable upsampling (better than interpolation)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(
                config.transformer_dim, 
                config.transformer_dim // 4,
                kernel_size=2, 
                stride=2
            ),
            nn.GELU(),  # Smooth activation
            LayerNorm2d(config.transformer_dim // 4),  # Stabilize training
            nn.ConvTranspose2d(
                config.transformer_dim // 4, 
                config.transformer_dim // 8,
                kernel_size=2, 
                stride=2
            ),
            nn.GELU(),
        )

        # Hypernetworks: per-mask MLPs that generate channel-wise weights
        # Instead of direct mask prediction, we predict weights for combining
        # upscaled features - more flexible and parameter-efficient
        self.output_hypernetworks_mlps = nn.ModuleList([
            MLP(
                input_dim=config.transformer_dim,
                hidden_dim=config.transformer_dim,
                output_dim=config.transformer_dim // 8,
                num_layers=3,
                activation=activation
            )
            for _ in range(config.num_mask_tokens)
        ])

        # IoU prediction head: estimates mask quality from IoU token
        self.iou_prediction_head = MLP(
            input_dim=config.transformer_dim,
            hidden_dim=config.iou_head_hidden_dim,
            output_dim=config.num_mask_tokens,
            num_layers=config.iou_head_depth,
            activation=activation
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights with small random values"""
        nn.init.normal_(self.iou_token.weight, std=0.02)
        nn.init.normal_(self.mask_tokens.weight, std=0.02)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: Optional[torch.Tensor],
        dense_prompt_embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate mask predictions from image and prompt embeddings.
        
        Args:
            image_embeddings: (B, C, H, W) dense image features from encoder
            image_pe: (1, C, H, W) positional encoding for image features
            sparse_prompt_embeddings: (B, N, C) point/box/text embeddings (or None)
            dense_prompt_embeddings: (B, C, H, W) mask embeddings (or zeros)
            
        Returns:
            masks: (B, num_mask_tokens, H_up, W_up) predicted masks
            iou_predictions: (B, num_mask_tokens) quality scores for each mask
        """
        B = image_embeddings.shape[0]

        # Step 1: Prepare output tokens (IoU + mask tokens)
        # Shape: (B, 1 + num_mask_tokens, C)
        output_tokens = torch.cat([
            self.iou_token.weight.unsqueeze(0).expand(B, -1, -1),  # (B, 1, C)
            self.mask_tokens.weight.unsqueeze(0).expand(B, -1, -1)  # (B, num_mask_tokens, C)
        ], dim=1)

        # Step 2: Concatenate with sparse prompt embeddings if provided
        tokens = output_tokens
        if sparse_prompt_embeddings is not None:
            tokens = torch.cat([tokens, sparse_prompt_embeddings], dim=1)
            # Shape: (B, 1 + num_mask_tokens + N_prompts, C)

        # Step 3: Combine image embeddings with dense prompt embeddings
        # Both are (B, C, H, W), element-wise addition
        src = image_embeddings + dense_prompt_embeddings
        _, C, H, W = src.shape

        # Flatten spatial dimensions for transformer: (B, H*W, C)
        src = src.flatten(2).permute(0, 2, 1)

        # Step 4: Prepare positional encoding
        # Expand from (1, C, H, W) to (B, H*W, C)
        pos_src = image_pe.flatten(2).permute(0, 2, 1).expand(B, -1, -1)

        # Step 5: Run two-way transformer
        # Returns updated queries and keys
        queries_out, keys_out = self.run_transformer(tokens, src, pos_src)
        # queries_out: (B, Q, C), keys_out: (B, H*W, C)

        # Step 6: Extract IoU and mask tokens
        iou_token_out = queries_out[:, 0, :]  # (B, C)
        mask_tokens_out = queries_out[:, 1:(1 + self.num_mask_tokens), :]  # (B, num_mask_tokens, C)

        # Step 7: Reshape image tokens back to spatial format
        src_spatial = keys_out.transpose(1, 2).view(B, C, H, W)  # (B, C, H, W)

        # Step 8: Upsample image features
        upscaled_embedding = self.output_upscaling(src_spatial)
        # Shape: (B, C_up, H_up, W_up) where C_up = transformer_dim // 8

        # Step 9: Generate masks using hypernetworks
        # Each mask token generates channel-wise weights via its MLP
        masks = []
        for i in range(self.num_mask_tokens):
            mask_token = mask_tokens_out[:, i, :]  # (B, C)
            
            # Generate channel-wise weights: (B, C_up)
            weights = self.output_hypernetworks_mlps[i](mask_token)
            
            # Reshape for broadcasting: (B, C_up, 1, 1)
            weights = weights.unsqueeze(-1).unsqueeze(-1)
            
            # Weighted combination of upscaled features
            # (B, C_up, H_up, W_up) * (B, C_up, 1, 1) -> (B, C_up, H_up, W_up)
            # Sum over channels: (B, 1, H_up, W_up)
            mask = (upscaled_embedding * weights).sum(dim=1, keepdim=True)
            masks.append(mask)

        # Concatenate all masks: (B, num_mask_tokens, H_up, W_up)
        masks = torch.cat(masks, dim=1)

        # Step 10: Predict IoU scores
        iou_pred = self.iou_prediction_head(iou_token_out)  # (B, num_mask_tokens)

        return masks, iou_pred

    def run_transformer(
        self, 
        tokens: torch.Tensor, 
        src: torch.Tensor, 
        pos_src: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the two-way transformer decoder.
        
        Args:
            tokens: (B, Q, C) output tokens (mask/IoU + prompts)
            src: (B, N, C) image tokens
            pos_src: (B, N, C) positional encoding for image tokens
            
        Returns:
            queries: (B, Q, C) updated output tokens
            keys: (B, N, C) updated image tokens
        """
        queries = tokens
        keys = src

        # Pass through each transformer block
        for layer in self.transformer:
            queries, keys = layer(queries, keys, pos_src)

        # Final normalization on output tokens
        queries = self.norm_final(queries)

        return queries, keys

    def predict_masks_iterative(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        prompt_encoder: nn.Module,
        points: Optional[torch.Tensor] = None,
        boxes: Optional[torch.Tensor] = None,
        text: Optional[Union[List[str], torch.Tensor]] = None,  # ← FIX: Add text parameter
        prev_masks: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Iterative mask refinement for improved accuracy with full multimodal support.
        
        The decoder predicts masks multiple times, each time using the
        previous best mask as additional input. This refinement process
        improves boundary quality and handles ambiguous cases.
        
        Args:
            image_embeddings: (B, C, H, W) from encoder
            image_pe: (1, C, H, W) positional encoding
            prompt_encoder: Module to encode prompts
            points: (B, N, 2) point coordinates (optional)
            boxes: (B, 4) box coordinates (optional)
            text: list of text descriptions or (B, text_len) token IDs (optional)
            prev_masks: (B, 1, H, W) initial mask (optional)
            
        Returns:
            masks_list: List of (B, num_mask_tokens, H, W) for each iteration
            iou_list: List of (B, num_mask_tokens) for each iteration
        """
        masks_list = []
        iou_list = []

        current_mask = prev_masks

        for i in range(self.inter_num):
            # Step 1: Encode prompts (including current mask as dense prompt)
            sparse_emb, dense_emb = prompt_encoder(
                points=points,
                boxes=boxes,
                masks=current_mask,
                text=text  # ← FIX: Pass text to prompt encoder
            )

            # Step 2: Predict masks
            masks, iou_pred = self.forward(
                image_embeddings, 
                image_pe, 
                sparse_emb, 
                dense_emb
            )

            # Store predictions
            masks_list.append(masks)
            iou_list.append(iou_pred)

            # Step 3: Select best mask for next iteration
            # Use IoU prediction to choose highest quality mask
            best_mask_idx = torch.argmax(iou_pred, dim=1)  # (B,)
            
            # Gather best masks using advanced indexing
            batch_indices = torch.arange(
                masks.shape[0], 
                device=masks.device
            )
            current_mask = masks[batch_indices, best_mask_idx]  # (B, H, W)
            current_mask = current_mask.unsqueeze(1)  # (B, 1, H, W)

            # Step 4: Resize mask to prompt encoder's expected resolution
            # Typically 1/4 of original image size
            current_mask = F.interpolate(
                current_mask,
                size=(self.config.img_size // 4, self.config.img_size // 4),
                mode='bilinear',
                align_corners=False
            )

        return masks_list, iou_list


class TwoWayTransformerBlock(nn.Module):
    """
    Two-way attention transformer block.
    
    This block enables bidirectional information flow:
    1. Output tokens attend to image features (cross-attention)
    2. Image features attend to output tokens (cross-attention)
    3. Both are updated with self-attention and feed-forward
    
    This architecture is crucial for the decoder to both:
    - Extract relevant features from the image
    - Allow image features to be refined by high-level mask semantics
    """
    
    def __init__(
        self, 
        embedding_dim: int, 
        num_heads: int, 
        mlp_dim: int, 
        activation = nn.GELU
    ):
        """
        Args:
            embedding_dim: Dimension of embeddings
            num_heads: Number of attention heads
            mlp_dim: Hidden dimension of feed-forward MLP
            activation: Activation function class
        """
        super().__init__()

        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Self-attention over output tokens (queries)
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        # Cross-attention: output tokens attend to image
        self.cross_attn_token_to_image = Attention(embedding_dim, num_heads)
        self.norm2 = nn.LayerNorm(embedding_dim)

        # Feed-forward network for output tokens
        self.mlp = MLP(
            input_dim=embedding_dim,
            hidden_dim=mlp_dim,
            output_dim=embedding_dim,
            num_layers=2,
            activation=activation
        )
        self.norm3 = nn.LayerNorm(embedding_dim)

        # Cross-attention: image tokens attend to output tokens
        self.cross_attn_image_to_token = Attention(embedding_dim, num_heads)
        self.norm4 = nn.LayerNorm(embedding_dim)

    def forward(
        self, 
        queries: torch.Tensor, 
        keys: torch.Tensor, 
        query_pe: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: (B, N_q, C) output tokens (mask/IoU tokens)
            keys: (B, N_k, C) image tokens
            query_pe: (B, N_k, C) positional encoding for keys
            
        Returns:
            queries_updated: (B, N_q, C)
            keys_updated: (B, N_k, C)
        """
        # Self-attention on output tokens
        # Allows mask tokens to interact with each other
        q = queries + self.self_attn(self.norm1(queries))

        # Cross-attention: output tokens attend to image
        # Extract relevant image features for each mask token
        q = q + self.cross_attn_token_to_image(
            self.norm2(q),  # Query from output tokens
            keys,           # Keys from image
            keys            # Values from image
        )

        # Feed-forward network
        # Non-linear transformation of output tokens
        queries = q + self.mlp(self.norm3(q))

        # Cross-attention: image tokens attend to output tokens
        # Allow image features to be refined by high-level mask information
        k = keys + self.cross_attn_image_to_token(
            self.norm4(keys),  # Query from image
            queries,           # Keys from output tokens
            queries            # Values from output tokens
        )

        return queries, k


class Attention(nn.Module):
    """
    Multi-head attention module with separate Q, K, V projections.
    
    This implementation uses separate linear layers for Q, K, V which is
    CRITICAL for cross-attention where queries, keys, and values come from
    different sources. A combined QKV projection (as in ViT's self-attention)
    would fail for cross-attention scenarios.
    """
    
    def __init__(self, embedding_dim: int, num_heads: int):
        """
        Args:
            embedding_dim: Total embedding dimension
            num_heads: Number of attention heads (must divide embedding_dim)
        """
        super().__init__()
        
        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
            
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Separate projections for Q, K, V
        # CRITICAL: This allows cross-attention with different Q, K, V sources
        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)

        # Output projection
        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self, 
        q: torch.Tensor, 
        k: Optional[torch.Tensor] = None, 
        v: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute multi-head attention.
        
        Args:
            q: (B, N, C) query tensor
            k: (B, M, C) key tensor (if None, use q for self-attention)
            v: (B, M, C) value tensor (if None, use k)
            
        Returns:
            out: (B, N, C) attended output
        """
        B, N, C = q.shape

        # Default to self-attention if k, v not provided
        if k is None:
            k = q
        if v is None:
            v = k

        # Project Q, K, V through separate linear layers
        q_proj = self.q_proj(q)  # (B, N, C)
        k_proj = self.k_proj(k)  # (B, M, C)
        v_proj = self.v_proj(v)  # (B, M, C)

        # Reshape for multi-head attention
        # (B, N, C) -> (B, N, num_heads, head_dim) -> (B, num_heads, N, head_dim)
        qh = q_proj.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # For K: transpose last two dims for matmul -> (B, num_heads, head_dim, M)
        kh = k_proj.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        
        # For V: same as Q -> (B, num_heads, M, head_dim)
        vh = v_proj.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Scaled dot-product attention
        # (B, H, N, D) @ (B, H, D, M) -> (B, H, N, M)
        attn_logits = torch.matmul(qh, kh) * (self.head_dim ** -0.5)
        attn = F.softmax(attn_logits, dim=-1)

        # Apply attention to values
        # (B, H, N, M) @ (B, H, M, D) -> (B, H, N, D)
        out_h = torch.matmul(attn, vh)

        # Reshape back: (B, H, N, D) -> (B, N, H, D) -> (B, N, C)
        out = out_h.permute(0, 2, 1, 3).reshape(B, N, C)

        # Final output projection
        out = self.proj(out)
        
        return out


class MLP(nn.Module):
    """
    Multi-layer perceptron with configurable depth.
    
    Combines best practices from both implementations:
    - Pythonic layer construction with zip
    - Proper handling of activation (both class and instance)
    - Clear structure for any number of layers
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        activation = nn.GELU
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            num_layers: Total number of layers (including output)
            activation: Activation function (class or instance)
        """
        super().__init__()
        
        assert num_layers >= 1, "num_layers must be at least 1"
        self.num_layers = num_layers

        # Build layer dimensions
        if num_layers == 1:
            # Direct input -> output
            layer_sizes = [(input_dim, output_dim)]
        else:
            # input -> hidden -> ... -> hidden -> output
            h = [hidden_dim] * (num_layers - 1)
            layer_sizes = list(zip([input_dim] + h, h + [output_dim]))

        # Create linear layers
        self.layers = nn.ModuleList([
            nn.Linear(in_features, out_features) 
            for in_features, out_features in layer_sizes
        ])

        # Handle activation (support both class and instance)
        if isinstance(activation, type):
            self.activation = activation()
        else:
            self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, ..., input_dim) input tensor
            
        Returns:
            (B, ..., output_dim) output tensor
        """
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # Apply activation to all layers except the last
            if i < self.num_layers - 1:
                x = self.activation(x)
        
        return x
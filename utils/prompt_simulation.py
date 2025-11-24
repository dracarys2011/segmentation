# prompt_simulation.py
import torch
import numpy as np
import cv2

class PromptSimulator:
    """
    Simulates user interactions for interactive segmentation training.
    Generates point clicks, bounding boxes, and text prompts based on ground truth masks.
    """
    def __init__(self, num_points=3, point_prob=0.7, box_prob=0.3, text_prob=0.5, organ_names=None):
        self.num_points = num_points
        self.point_prob = point_prob
        self.box_prob = box_prob
        self.text_prob = text_prob  # ← NEW
        self.organ_names = organ_names or [  # ← NEW
            "liver", "kidney", "spleen", "pancreas", "lung", 
            "heart", "stomach", "bladder", "tumor", "lesion"
        ]

    # -------------------------------------------------------------------------
    # MAIN: CLICK SIMULATION
    # -------------------------------------------------------------------------
    def simulate_clicks(self, mask, prev_pred=None, positive_ratio=0.7):
        mask_np = self._to_numpy(mask)
        mask_shape = mask_np.shape

        # Compute FN & FP regions
        if prev_pred is not None:
            prev_np = self._to_numpy(prev_pred)
            
            # Resize prev_pred to match mask dimensions if needed
            if prev_np.shape != mask_shape:
                prev_np = cv2.resize(prev_np, (mask_shape[1], mask_shape[0]), 
                                   interpolation=cv2.INTER_NEAREST)
                
            prev_bin = (prev_np > 0.5).astype(np.uint8)
            
            # Ensure shapes match for element-wise operations
            if prev_bin.shape != mask_shape:
                prev_bin = cv2.resize(prev_bin, (mask_shape[1], mask_shape[0]), 
                                    interpolation=cv2.INTER_NEAREST)

            fn_mask = (mask_np == 1) & (prev_bin == 0)   # false negatives
            fp_mask = (mask_np == 0) & (prev_bin == 1)   # false positives
        else:
            fn_mask = mask_np.copy()                     # foreground
            fp_mask = (mask_np == 0).astype(np.uint8)    # background

        points = []
        labels = []

        # number of pos/neg clicks
        num_pos = int(self.num_points * positive_ratio)
        num_neg = self.num_points - num_pos

        # SMART CLICK SELECTION
        pos_coords = self._sample_from_mask(fn_mask, num_pos)
        neg_coords = self._sample_from_mask(fp_mask, num_neg)

        # accumulate
        points.extend(pos_coords)
        labels.extend([1] * len(pos_coords))

        points.extend(neg_coords)
        labels.extend([0] * len(neg_coords))

        # fallback: center click
        if len(points) == 0:
            h, w = mask_np.shape
            cx, cy = w // 2, h // 2
            points = [[cx, cy]]
            labels = [1 if mask_np[cy, cx] > 0.5 else 0]

        return (
            torch.tensor(points, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long)
        )

    # -------------------------------------------------------------------------
    # SMART SAMPLING: Largest Connected Component → centroid
    # -------------------------------------------------------------------------
    def _sample_from_mask(self, mask, num_samples):
        """Return up to num_samples (x,y) clicks from largest error regions."""

        if mask.sum() == 0:
            return []

        mask_uint8 = mask.astype(np.uint8)

        # connected components
        num_labels, labels = cv2.connectedComponents(mask_uint8)
        if num_labels <= 1:
            return []

        # compute area of each component (skip label 0)
        areas = []
        for i in range(1, num_labels):
            areas.append(np.sum(labels == i))

        largest = np.argsort(areas)[::-1] + 1  # component ids

        coords_out = []

        # Strategy 1: centroid of largest areas
        for comp_id in largest[:num_samples]:
            ys, xs = np.where(labels == comp_id)
            if len(xs) == 0:
                continue
            cy, cx = ys.mean().astype(int), xs.mean().astype(int)
            coords_out.append([cx, cy])  # convert to (x,y)

        # Strategy 2: fallback random sampling if needed
        if len(coords_out) < num_samples:
            ys, xs = np.where(mask_uint8 > 0)
            if len(xs) > 0:
                remain = num_samples - len(coords_out)
                idxs = np.random.choice(len(xs), remain, replace=True)
                coords_out.extend([[int(xs[i]), int(ys[i])] for i in idxs])

        return coords_out

    # -------------------------------------------------------------------------
    # BOUNDING BOX
    # -------------------------------------------------------------------------
    def get_bbox_from_mask(self, mask):
        mask_np = self._to_numpy(mask)
        ys, xs = np.where(mask_np > 0.5)

        if len(xs) == 0:
            return torch.tensor([0, 0, 1, 1], dtype=torch.float32)

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # paper uses 5px margin
        margin = 5
        x_min = max(0, x_min - margin)
        y_min = max(0, y_min - margin)
        x_max = min(mask_np.shape[1] - 1, x_max + margin)
        y_max = min(mask_np.shape[0] - 1, y_max + margin)

        return torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)

    def add_jitter_to_bbox(self, bbox, jitter=10):
        bbox = bbox.clone()
        noise = torch.randn(4) * jitter
        bbox = bbox + noise

        # valid box
        bbox = torch.clamp(bbox, min=0)
        bbox[2] = max(bbox[2], bbox[0] + 1)
        bbox[3] = max(bbox[3], bbox[1] + 1)

        return bbox
    # -------------------------------------------------------------------------
    # NEW: TEXT PROMPT GENERATION
    # -------------------------------------------------------------------------
    def generate_text_prompt(self):
        """Generate a text prompt describing the segmentation target."""
        organ = np.random.choice(self.organ_names)
        templates = [
            f"A segmentation area of a {organ}",
            f"Segment the {organ}",
            f"{organ} region",
            f"The {organ} in this image"
        ]
        return np.random.choice(templates)
    # -------------------------------------------------------------------------
    # PROMPT SELECTION
    # -------------------------------------------------------------------------
    def generate_prompts(self, mask, prev_pred=None, include_text=True):  # ← MODIFIED
        prompts = {}

        use_points = np.random.rand() < self.point_prob
        use_boxes = np.random.rand() < self.box_prob
        use_text = include_text and (np.random.rand() < self.text_prob)  # ← NEW

        if not use_points and not use_boxes:
            use_points = True

        if use_points:
            pts, lbls = self.simulate_clicks(mask, prev_pred)
            prompts["points"] = {
                "coords": pts.unsqueeze(0),
                "labels": lbls.unsqueeze(0)
            }

        if use_boxes:
            bbox = self.get_bbox_from_mask(mask)
            bbox = self.add_jitter_to_bbox(bbox, jitter=5)
            prompts["boxes"] = bbox.unsqueeze(0)

        # ← NEW: Add text prompts
        if use_text:
            prompts["text"] = self.generate_text_prompt()

        return prompts

    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------
    def _to_numpy(self, x):
        if torch.is_tensor(x):
            x = x.squeeze()  # convert (1,H,W) → (H,W)
            return x.cpu().numpy()
        return x

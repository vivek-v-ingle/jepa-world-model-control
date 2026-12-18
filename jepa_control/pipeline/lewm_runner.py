"""
Runtime CEM policy runner for LeWorldModel (LeWM: End-to-End Pixel JEPA + SIGReg)
trained on Fairino FR10 HDF5 episodes.
"""

from __future__ import annotations

import logging
import sys
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
LEWM_DIR = ROOT.parent / "le-wm"
if str(LEWM_DIR) not in sys.path:
    sys.path.insert(0, str(LEWM_DIR))

from module import ARPredictor, Embedder, MLP

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class LeWorldModelFR10(nn.Module):
    """~11M parameter LeWorldModel (ViT-Tiny/16 encoder + MLP projector + ARPredictor)."""

    def __init__(self, embed_dim: int = 192, history_size: int = 3, action_dim: int = 7):
        super().__init__()
        self.encoder = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
        self.projector = MLP(input_dim=embed_dim, hidden_dim=512, output_dim=embed_dim)
        self.action_encoder = Embedder(input_dim=action_dim, smoothed_dim=action_dim, emb_dim=embed_dim)
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=6,
            heads=6,
            mlp_dim=768,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
        )
        self.pred_proj = MLP(input_dim=embed_dim, hidden_dim=512, output_dim=embed_dim)

    def encode_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        b, t = pixels.shape[:2]
        flat = pixels.reshape(b * t, *pixels.shape[2:])
        feat = self.encoder(flat)
        emb = self.projector(feat)
        return emb.reshape(b, t, -1)


class LeWMRunner:
    """Closed-loop CEM planner wrapping a trained LeWorldModelFR10 checkpoint."""

    def __init__(self, config: Dict, ckpt_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(ckpt_path or (ROOT / "artifacts" / "lewm" / "lewm_fr10.pt"))
        if not path.exists():
            raise FileNotFoundError(f"LeWorldModel checkpoint not found: {path}")

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.embed_dim = int(ckpt.get("embed_dim", 192))
        self.history_size = int(ckpt.get("history_size", 3))
        self.img_size = int(ckpt.get("img_size", 224))
        self.act_mean = np.asarray(ckpt["act_mean"], dtype=np.float32)
        self.act_std = np.asarray(ckpt["act_std"], dtype=np.float32)

        self.model = LeWorldModelFR10(
            embed_dim=self.embed_dim,
            history_size=self.history_size,
            action_dim=len(self.act_mean),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        planner_cfg = config.get("planner", {})
        self.cem_iters = int(planner_cfg.get("cem_steps", planner_cfg.get("num_iterations", 3)))
        self.num_samples = int(planner_cfg.get("samples", planner_cfg.get("num_samples", 64)))
        self.horizon = int(planner_cfg.get("rollout", planner_cfg.get("horizon", 2)))
        self.topk = int(planner_cfg.get("topk", 8))

        self.last_prediction_error: Optional[float] = None
        self.last_retarget_info: Dict = {}
        self._last_pred_emb: Optional[torch.Tensor] = None
        self._hist_embs: deque = deque(maxlen=self.history_size)
        self._hist_acts: deque = deque(maxlen=self.history_size)

        logger.info(
            f"LeWMRunner loaded {path.name} (epoch={ckpt.get('epoch')}, val_mse={ckpt.get('val_pred_mse', 0):.5f}) "
            f"on {self.device} | CEM: iter={self.cem_iters}, samples={self.num_samples}, horizon={self.horizon}"
        )

    def reset(self):
        self._last_pred_emb = None
        self.last_prediction_error = None
        self._hist_embs.clear()
        self._hist_acts.clear()

    def _preprocess(self, img_rgb: np.ndarray) -> torch.Tensor:
        im = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        im = im.transpose(2, 0, 1).astype(np.float32) / 255.0
        im = (im - _IMAGENET_MEAN) / _IMAGENET_STD
        return torch.from_numpy(im).unsqueeze(0).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def _encode(self, img_rgb: np.ndarray) -> torch.Tensor:
        pix = self._preprocess(img_rgb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            return self.model.encode_frames(pix)[0, 0]  # [D]

    @torch.no_grad()
    def step(
        self,
        current_obs_rgb: np.ndarray,
        current_robot_pose: np.ndarray,
        ref_curr_rgb: np.ndarray,
        ref_target_rgb: np.ndarray,
        retarget_goal: bool = False,
    ) -> Tuple[np.ndarray, torch.Tensor, float, bool, str]:
        z_curr = self._encode(current_obs_rgb)
        z_goal = self._encode(ref_target_rgb)

        if self._last_pred_emb is not None:
            self.last_prediction_error = float((self._last_pred_emb - z_curr).abs().mean().item())

        dist = float((z_curr - z_goal).abs().mean().item())

        # Seed history buffer on first step
        if len(self._hist_embs) == 0:
            zero_act = torch.zeros(len(self.act_mean), device=self.device, dtype=z_curr.dtype)
            for _ in range(self.history_size):
                self._hist_embs.append(z_curr)
                self._hist_acts.append(zero_act)
        else:
            self._hist_embs.append(z_curr)

        # Batched CEM in normalized action space
        n_act = len(self.act_mean)
        mean = torch.zeros((self.horizon, n_act), device=self.device, dtype=torch.float32)
        std = torch.ones((self.horizon, n_act), device=self.device, dtype=torch.float32)

        hist_e = torch.stack(list(self._hist_embs), dim=0)  # [H, D]
        hist_a = torch.stack(list(self._hist_acts)[-self.history_size:], dim=0)  # [H, A]

        for _ in range(self.cem_iters):
            noise = torch.randn((self.num_samples, self.horizon, n_act), device=self.device)
            samples = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -2.5, 2.5)  # [N, T, A]

            ctx_e = hist_e.unsqueeze(0).expand(self.num_samples, -1, -1).clone()
            ctx_a = hist_a.unsqueeze(0).expand(self.num_samples, -1, -1).clone()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                for t in range(self.horizon):
                    act_t = samples[:, t : t + 1, :]  # [N, 1, A]
                    act_emb_in = torch.cat([ctx_a[:, 1:, :], act_t.to(ctx_a.dtype)], dim=1)
                    act_emb = self.model.action_encoder(act_emb_in)
                    pred = self.model.predictor(ctx_e, act_emb)
                    next_z = self.model.pred_proj(pred[:, -1, :])  # [N, D]
                    ctx_e = torch.cat([ctx_e[:, 1:, :], next_z.unsqueeze(1)], dim=1)
                    ctx_a = act_emb_in

            costs = (ctx_e[:, -1, :].float() - z_goal.float().unsqueeze(0)).abs().mean(dim=-1)
            elite_idx = torch.topk(costs, min(self.topk, self.num_samples), largest=False).indices
            elites = samples[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp_min(0.05)

        best_norm_act = mean[0]
        self._hist_acts.append(best_norm_act.to(z_curr.dtype))

        # Predict 1-step ahead latent for next-step prediction error telemetry
        ctx_e1 = torch.stack(list(self._hist_embs), dim=0).unsqueeze(0)
        ctx_a1 = torch.stack(list(self._hist_acts), dim=0).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            act_emb1 = self.model.action_encoder(ctx_a1)
            pred1 = self.model.predictor(ctx_e1, act_emb1)
            self._last_pred_emb = self.model.pred_proj(pred1[0, -1, :])

        action_7d = best_norm_act.detach().cpu().numpy() * self.act_std + self.act_mean
        return action_7d.astype(np.float32), z_goal, dist, False, "lewm_cem"

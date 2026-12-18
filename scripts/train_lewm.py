#!/usr/bin/env python3
"""
Train LeWorldModel (LeWM: End-to-End Pixel JEPA + SIGReg) on Fairino FR10 HDF5 episodes.
Uses SIGReg, ARPredictor, Embedder, and MLP from /home/fr10/fr10_ws/src/le-wm/module.py
with a scratch ViT-Tiny/16 encoder (~15M total params) on 224x224 RGB frames + 7D actions.
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import h5py
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
LEWM_DIR = ROOT.parent / "le-wm"
if str(LEWM_DIR) not in sys.path:
    sys.path.insert(0, str(LEWM_DIR))

from module import ARPredictor, Embedder, MLP, SIGReg

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainLeWM")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class FairinoSequenceDataset(Dataset):
    """Sliding-window dataset over Fairino HDF5 episodes (observations/images/camera_front + actions)."""

    def __init__(self, h5_paths: List[Path], seq_len: int = 4, img_size: int = 224):
        self.seq_len = seq_len
        self.img_size = img_size
        self.episodes: List[Tuple[np.ndarray, np.ndarray]] = []
        self.index: List[Tuple[int, int]] = []
        all_actions = []

        for p in sorted(h5_paths):
            with h5py.File(p, "r") as f:
                if "observations/images/camera_front" not in f or "actions" not in f:
                    continue
                imgs = f["observations/images/camera_front"][:]
                acts = f["actions"][:].astype(np.float32)
            if len(imgs) < seq_len:
                continue
            resized = np.empty((len(imgs), 3, img_size, img_size), dtype=np.float32)
            for i in range(len(imgs)):
                im = cv2.resize(imgs[i], (img_size, img_size), interpolation=cv2.INTER_AREA)
                im = im.transpose(2, 0, 1).astype(np.float32) / 255.0
                resized[i] = (im - IMAGENET_MEAN) / IMAGENET_STD
            ep_idx = len(self.episodes)
            self.episodes.append((resized, acts))
            all_actions.append(acts)
            for start in range(len(imgs) - seq_len + 1):
                self.index.append((ep_idx, start))

        if not self.index:
            raise RuntimeError("No valid training sequences found.")
        cat_acts = np.concatenate(all_actions, axis=0)
        self.act_mean = cat_acts.mean(axis=0)
        self.act_std = np.maximum(cat_acts.std(axis=0), 1e-4)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ep_idx, start = self.index[idx]
        imgs, acts = self.episodes[ep_idx]
        pix = torch.from_numpy(imgs[start : start + self.seq_len])
        act = torch.from_numpy((acts[start : start + self.seq_len] - self.act_mean) / self.act_std)
        return pix, act


class LeWorldModelFR10(nn.Module):
    """~15M parameter LeWorldModel (ViT-Tiny/16 encoder + MLP projector + ARPredictor)."""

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

    def forward(self, pixels: torch.Tensor, actions: torch.Tensor, history_size: int = 3, num_preds: int = 1):
        emb = self.encode_frames(pixels)
        act_emb = self.action_encoder(actions)
        ctx_emb = emb[:, :history_size]
        ctx_act = act_emb[:, :history_size]
        pred = self.predictor(ctx_emb, ctx_act)
        b, t, d = pred.shape
        pred = self.pred_proj(pred.reshape(b * t, d)).reshape(b, t, d)
        tgt = emb[:, num_preds : num_preds + history_size]
        return emb, pred, tgt


def main():
    parser = argparse.ArgumentParser(description="Train LeWorldModel on Fairino FR10 HDF5 episodes")
    parser.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "fairino_episodes"))
    parser.add_argument("--out", type=str, default=str(ROOT / "artifacts" / "lewm" / "lewm_fr10.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--sigreg_weight", type=float, default=0.09)
    parser.add_argument("--history_size", type=int, default=3)
    parser.add_argument("--num_preds", type=int, default=1)
    args = parser.parse_args()

    h5_paths = sorted(Path(args.data_dir).glob("*.h5"))
    logger.info(f"Loading {len(h5_paths)} HDF5 episodes from {args.data_dir}...")
    seq_len = args.history_size + args.num_preds
    full_ds = FairinoSequenceDataset(h5_paths, seq_len=seq_len, img_size=224)

    n_val = max(1, int(0.15 * len(full_ds)))
    n_train = max(1, len(full_ds) - n_val)
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeWorldModelFR10(embed_dim=192, history_size=args.history_size).to(device)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Initialized LeWorldModelFR10 ({n_params:,} params) on {device} | train_seqs={n_train}, val_seqs={n_val}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_pred, tr_sig = [], []
        for pix, act in train_loader:
            pix, act = pix.to(device), act.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                emb, pred, tgt = model(pix, act, args.history_size, args.num_preds)
                pred_loss = (pred - tgt).pow(2).mean()
                sig_loss = sigreg(emb.float().transpose(0, 1))
                loss = pred_loss + args.sigreg_weight * sig_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_pred.append(float(pred_loss.item()))
            tr_sig.append(float(sig_loss.item()))

        model.eval()
        va_losses = []
        with torch.no_grad():
            for pix, act in val_loader:
                pix, act = pix.to(device), act.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    emb, pred, tgt = model(pix, act, args.history_size, args.num_preds)
                    va_losses.append(float((pred - tgt).pow(2).mean().item()))

        mean_tr_p = float(np.mean(tr_pred))
        mean_tr_s = float(np.mean(tr_sig))
        mean_va = float(np.mean(va_losses)) if va_losses else mean_tr_p

        if mean_va <= best_val:
            best_val = mean_va
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "act_mean": full_ds.act_mean,
                    "act_std": full_ds.act_std,
                    "history_size": args.history_size,
                    "embed_dim": 192,
                    "img_size": 224,
                    "epoch": epoch,
                    "val_pred_mse": best_val,
                    "num_episodes": len(full_ds.episodes),
                },
                out_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            logger.info(
                f"Epoch {epoch:03d}/{args.epochs} | pred_mse={mean_tr_p:.5f} | sigreg={mean_tr_s:.5f} | "
                f"val_mse={mean_va:.5f} | best_val={best_val:.5f}"
            )

    logger.info(f"✅ LeWorldModel training finished in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

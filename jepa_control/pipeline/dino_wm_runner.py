import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np
import cv2
import torch
import torch.nn.functional as F

# Ensure Meta FAIR jepa-wms repo is on sys.path (honors TORCH_HOME if running from external disk)
TORCH_CACHE_DIR = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
HUB_DIR = TORCH_CACHE_DIR / "hub" / "facebookresearch_jepa-wms_main"
if HUB_DIR.exists() and str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

logger = logging.getLogger(__name__)

class _TimmDinoV3Encoder(torch.nn.Module):
    """DINOv3 ViT-L/16 encoder wrapper using timm's ungated LVD-1689M weights."""

    def __init__(self):
        super().__init__()
        import timm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.base_model = timm.create_model(
            "vit_large_patch16_dinov3.lvd1689m",
            pretrained=False,
            num_classes=0,
        )
        try:
            weights_path = hf_hub_download(
                repo_id="timm/vit_large_patch16_dinov3.lvd1689m",
                filename="model.safetensors",
                local_files_only=True,
            )
        except Exception:
            weights_path = hf_hub_download(
                repo_id="timm/vit_large_patch16_dinov3.lvd1689m",
                filename="model.safetensors",
            )
        state_dict = load_file(weights_path, device="cpu")
        msg = self.base_model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded DINOv3 ViT-L/16 weights via timm ({msg})")
        self.patch_size = 16
        self.num_features = self.base_model.num_features
        self.num_heads = 16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.base_model.forward_features(x)
        return feats[:, self.base_model.num_prefix_tokens :, :]


def _ensure_vjepa2_encoder_checkpoint() -> Path:
    """Returns local path to converted V-JEPA 2 ViT-Giant encoder checkpoint."""
    torch_cache_dir = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
    ckpt_dir = torch_cache_dir / "hub" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / "vjepa2_vitg_encoder.pth"
    if out_path.exists():
        return out_path

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    try:
        sf_path = hf_hub_download(
            repo_id="facebook/vjepa2-vitg-fpc64-256",
            filename="model.safetensors",
            local_files_only=True,
        )
    except Exception:
        sf_path = hf_hub_download(
            repo_id="facebook/vjepa2-vitg-fpc64-256",
            filename="model.safetensors",
        )

    logger.info("Converting V-JEPA 2 ViT-G safetensors encoder to jepa-wms format...")
    src_sd = load_file(sf_path, device="cpu")
    out_sd = {
        "patch_embed.proj.weight": src_sd["encoder.embeddings.patch_embeddings.proj.weight"],
        "patch_embed.proj.bias": src_sd["encoder.embeddings.patch_embeddings.proj.bias"],
        "norm.weight": src_sd["encoder.layernorm.weight"],
        "norm.bias": src_sd["encoder.layernorm.bias"],
    }
    for i in range(40):
        pfx = f"encoder.layer.{i}"
        dst = f"blocks.{i}"
        for sub in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"]:
            out_sd[f"{dst}.{sub}"] = src_sd[f"{pfx}.{sub}"]
        out_sd[f"{dst}.attn.qkv.weight"] = torch.cat(
            [
                src_sd[f"{pfx}.attention.query.weight"],
                src_sd[f"{pfx}.attention.key.weight"],
                src_sd[f"{pfx}.attention.value.weight"],
            ],
            dim=0,
        )
        out_sd[f"{dst}.attn.qkv.bias"] = torch.cat(
            [
                src_sd[f"{pfx}.attention.query.bias"],
                src_sd[f"{pfx}.attention.key.bias"],
                src_sd[f"{pfx}.attention.value.bias"],
            ],
            dim=0,
        )
        out_sd[f"{dst}.attn.proj.weight"] = src_sd[f"{pfx}.attention.proj.weight"]
        out_sd[f"{dst}.attn.proj.bias"] = src_sd[f"{pfx}.attention.proj.bias"]
        out_sd[f"{dst}.mlp.fc1.weight"] = src_sd[f"{pfx}.mlp.fc1.weight"]
        out_sd[f"{dst}.mlp.fc1.bias"] = src_sd[f"{pfx}.mlp.fc1.bias"]
        out_sd[f"{dst}.mlp.fc2.weight"] = src_sd[f"{pfx}.mlp.fc2.weight"]
        out_sd[f"{dst}.mlp.fc2.bias"] = src_sd[f"{pfx}.mlp.fc2.bias"]

    tmp_path = out_path.with_suffix(".pth.tmp")
    torch.save({"encoder": out_sd}, tmp_path)
    tmp_path.replace(out_path)
    logger.info(f"Saved converted V-JEPA 2 ViT-G encoder checkpoint to {out_path}")
    return out_path


class DinoWMRunner:
    """
    Closed-loop Visual Manipulation Runner using Meta FAIR's JEPA World Models:
      - dino_wm_droid: DINOv2 ViT-S/14 + 6-layer ViTPredictor (224x224)
      - jepa_wm_droid: DINOv3 ViT-L/16 + 12-layer AdaLN Predictor (256x256)
      - vjepa2_ac_droid: V-JEPA 2 ViT-Giant + 24-layer AC Predictor (256x256)

    Planning: Model Predictive Path Planning via Cross-Entropy Method (CEMPlanner).
    """

    def __init__(self, config: Dict[str, Any], device: Optional[torch.device] = None):
        self.config = config
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        
        logger.info(f"Initializing DinoWMRunner with device: {self.device}")
        
        # 1. Load Meta FAIR dino_wm_droid model and preprocessor
        try:
            from evals.simu_env_planning.planning.planning.planner import CEMPlanner, MPPIPlanner
            from evals.simu_env_planning.planning.planning.objectives import ReprTargetDistL1MPCObjective
        except ImportError as e:
            logger.error(f"Failed to import jepa-wms planning modules: {e}")
            raise

        logger.info("Loading Meta FAIR dino_wm_droid model...")
        self.model = self._load_droid_model(device=self.device)
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        # 2. Configure CEM Planner matching official Meta FAIR DROID benchmark
        dino_cfg = config.get("dino_wm", {})
        planner_cfg = config.get("planner", {})
        mpc_cfg = planner_cfg.get("mpc", {})
        
        self.iterations = dino_cfg.get("cem_steps", 15)
        self.num_samples = dino_cfg.get("samples", 300)
        self.horizon = dino_cfg.get("rollout", 3)
        self.num_elites = dino_cfg.get("topk", 10)
        self.var_scale = dino_cfg.get("var_scale", 0.1)
        self.l1_threshold = dino_cfg.get("l1_threshold", 0.70)

        self.planner = CEMPlanner(
            unroll=self.model.unroll,
            iterations=self.iterations,
            num_samples=self.num_samples,
            horizon=self.horizon,
            action_dim=7,
            num_elites=self.num_elites,
            var_scale=self.var_scale,
            max_norms=[0.1, 0.75],
            max_norm_dims=[[0, 1, 2, 3, 4, 5], [6]],
            num_act_stepped=1,
        )

        self.step_count = 0
        self.active_goal_latent = None
        self.current_latent = None
        self.last_predicted_latent: Optional[torch.Tensor] = None
        self.last_prediction_error: Optional[float] = None
        self.last_retarget_info: Dict[str, Any] = {}

        # 3. Initialize DINOv2 Latent Patch Attention Retargeter
        from jepa_control.planner.latent_patch_attention import DinoLatentPatchAttention
        nominal_cfg = dino_cfg.get("nominal_bottle_patch", "auto")
        if isinstance(nominal_cfg, (list, tuple)):
            nominal_patch = tuple(nominal_cfg)
        else:
            nominal_patch = "auto"
        patch_temp = float(dino_cfg.get("patch_temp", 0.05))
        use_centering = dino_cfg.get("feature_centering", True)

        self.retargeter = DinoLatentPatchAttention(
            nominal_bottle_patch=nominal_patch,
            temperature=patch_temp,
            use_feature_centering=use_centering,
            device=self.device,
        )

        logger.info(
            f"DinoWMRunner initialized (CEM: iter={self.iterations}, samples={self.num_samples}, "
            f"horizon={self.horizon}, var_scale={self.var_scale} | Retargeter: nominal={nominal_patch})"
        )

    def _load_droid_model(self, device: torch.device):
        """Loads Meta FAIR DINO-WM / JEPA-WM / V-JEPA-2-AC DROID models from local cache or HF."""
        from huggingface_hub import hf_hub_download
        from app.vjepa_wm.utils import init_video_model, load_checkpoint_state_dict
        from app.vjepa_wm.video_wm import VideoWM
        from app.vjepa_wm.modelcustom.simu_env_planning.vit_enc_preds import EncPredWM
        from app.plan_common.models.AdaLN_vit import vit_predictor_AdaLN

        model_name = self.config.get("dino_wm", {}).get("model_variant", "dino_wm_droid")
        try:
            ckpt_path = hf_hub_download(
                repo_id="facebook/jepa-wms",
                filename=f"{model_name}.pth.tar",
                local_files_only=True,
            )
        except Exception:
            ckpt_path = hf_hub_download(
                repo_id="facebook/jepa-wms",
                filename=f"{model_name}.pth.tar",
            )

        is_jepa_wm = "jepa_wm" in model_name
        is_vjepa2_ac = "vjepa2_ac" in model_name

        if is_vjepa2_ac:
            enc_ckpt_path = _ensure_vjepa2_encoder_checkpoint()
            kwargs = {
                "grid_size": 16,
                "tubelet_size_enc": 1,
                "use_activation_checkpointing": False,
                "action_conditioning": "token",
                "proprio_encoding": "token",
                "num_frames_pred": 512,
                "enc_type": "vjepa",
                "enc_version": "v2_open",
                "pretrain_enc_path": str(enc_ckpt_path),
                "pretrain_enc_ckpt_key": "encoder",
                "embed_dim": 1408,
                "enc_use_rope": True,
                "enc_name": "vit_giant_xformers",
                "use_sdpa_enc": True,
                "num_frames_enc": 512,
                "uniform_power": True,
                "action_tokens": 1,
                "action_emb_dim": 0,
                "act_mlp": False,
                "action_encoder_inpred": True,
                "proprio_tokens": 0,
                "proprio_emb_dim": 0,
                "prop_mlp": False,
                "proprio_encoder_inpred": True,
                "tubelet_size": 1,
                "pred_num_heads": 16,
                "pred_depth": 24,
                "pred_embed_dim": 1024,
                "pred_use_extrinsics": False,
                "pred_type": "vjepa2_ac",
                "act_pred_projector": None,
                "use_rope": True,
                "device": device,
                "img_size": 256,
                "action_dim": 7,
                "proprio_dim": 0,
                "cfgs_attn_pattern": {"local_window_time": 8, "local_window_h": -1, "local_window_w": -1},
                "use_proprio": False,
                "use_action": True,
            }
            predictor, encoder, action_encoder, proprio_encoder = init_video_model(**kwargs)
            img_sz = 256
            enc_type = "vjepa"
            pred_type = "vjepa2_ac"
            act_cond = "token"
            prop_enc_mode = "token"
            act_inpred = True
            prop_inpred = True
            act_tok = 1
            dup_image = True
            normalize_reps = True
            proprio_mode = "compute_new_pose"
            self._use_raw_rgb_255 = True
            norm_stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        elif is_jepa_wm:
            encoder = _TimmDinoV3Encoder().to(device).eval()
            for p in encoder.parameters():
                p.requires_grad = False
            predictor = vit_predictor_AdaLN(
                img_size=256,
                patch_size=encoder.patch_size,
                num_frames=4,
                tubelet_size=1,
                embed_dim=1024,
                predictor_embed_dim=1024,
                depth=12,
                num_heads=16,
                use_silu=False,
                use_rope=True,
                local_window=(-1, -1, -1),
                use_activation_checkpointing=False,
                action_dim=7,
                proprio_dim=0,
                act_mlp=False,
                prop_mlp=False,
                proprio_encoder_inpred=False,
                action_encoder_inpred=True,
                proprio_encoding="none",
                proprio_emb_dim=0,
                proprio_tokens=0,
                init_scale_factor_adaln=10,
            ).to(device)
            action_encoder = None
            proprio_encoder = None
            img_sz = 256
            enc_type = "dino"
            pred_type = "AdaLN"
            act_cond = "token"
            prop_enc_mode = "none"
            act_inpred = True
            prop_inpred = False
            act_tok = 1
            dup_image = False
            normalize_reps = False
            proprio_mode = "predict_proprio"
            self._use_raw_rgb_255 = True
            norm_stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        else:
            kwargs = {
                "grid_size": 16,
                "tubelet_size_enc": 1,
                "use_activation_checkpointing": False,
                "action_conditioning": "feature",
                "proprio_encoding": "feature",
                "num_frames_pred": 4,
                "enc_type": "dino",
                "enc_version": "dinov2_vits14",
                "pretrain_enc_path": None,
                "pretrain_enc_ckpt_key": "target_encoder",
                "embed_dim": 384,
                "enc_use_rope": False,
                "enc_name": "vit_large",
                "use_sdpa_enc": True,
                "num_frames_enc": 16,
                "uniform_power": True,
                "action_tokens": 0,
                "action_emb_dim": 10,
                "act_mlp": False,
                "action_encoder_inpred": False,
                "proprio_tokens": 0,
                "proprio_emb_dim": 0,
                "prop_mlp": False,
                "proprio_encoder_inpred": False,
                "tubelet_size": 1,
                "pred_num_heads": 16,
                "pred_depth": 6,
                "pred_embed_dim": 384,
                "pred_use_extrinsics": False,
                "pred_type": "dino_wm",
                "act_pred_projector": False,
                "device": device,
                "img_size": 224,
                "action_dim": 7,
                "proprio_dim": 0,
                "cfgs_attn_pattern": None,
                "use_proprio": False,
                "use_action": True,
            }
            predictor, encoder, action_encoder, proprio_encoder = init_video_model(**kwargs)
            img_sz = 224
            enc_type = "dino"
            pred_type = "dino_wm"
            act_cond = "feature"
            prop_enc_mode = "feature"
            act_inpred = False
            prop_inpred = False
            act_tok = 0
            dup_image = False
            normalize_reps = False
            proprio_mode = "predict_proprio"
            self._use_raw_rgb_255 = False
            norm_stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        predictor, action_encoder, proprio_encoder, _, _, _ = load_checkpoint_state_dict(
            checkpoint=ckpt_data,
            predictor=predictor,
            action_encoder=action_encoder,
            proprio_encoder=proprio_encoder,
        )

        video_wm = VideoWM(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            proprio_encoder=proprio_encoder,
            enc_type=enc_type,
            pred_type=pred_type,
            grid_size=16,
            tubelet_size_enc=1,
            img_size=img_sz,
            action_dim=7,
            proprio_dim=0,
            action_tokens=act_tok,
            proprio_tokens=0,
            use_action=True,
            use_proprio=False,
            action_skip=1,
            frameskip=1,
            action_conditioning=act_cond,
            proprio_encoding=prop_enc_mode,
            action_encoder_inpred=act_inpred,
            proprio_encoder_inpred=prop_inpred,
            batchify_video=True,
            dup_image=dup_image,
            normalize_reps=normalize_reps,
            heads={},
            device=device,
        ).to(device).eval()

        self.img_size = img_sz

        from app.plan_common.datasets import get_data_stats
        from app.plan_common.datasets.preprocessor import Preprocessor
        from app.plan_common.datasets.transforms import make_transforms, make_inverse_transforms

        data_stats = get_data_stats("droid")
        self.preprocessor = Preprocessor(
            action_mean=torch.tensor(data_stats["action_mean"]),
            action_std=torch.tensor(data_stats["action_std"]),
            state_mean=torch.tensor(data_stats["state_mean"]),
            state_std=torch.tensor(data_stats["state_std"]),
            proprio_mean=torch.tensor(data_stats["proprio_mean"]),
            proprio_std=torch.tensor(data_stats["proprio_std"]),
            transform=make_transforms(img_size=self.img_size, normalize=norm_stats),
            inverse_transform=make_inverse_transforms(img_size=self.img_size, normalize=norm_stats),
        )

        enc_pred_wm = EncPredWM(
            model=video_wm,
            action_dim=7,
            preprocessor=self.preprocessor,
            ctxt_window=2,
            proprio_mode=proprio_mode,
        ).to(device).eval()

        return enc_pred_wm

    def preprocess_image(self, img_bgr: np.ndarray) -> torch.Tensor:
        """
        Converts camera/reference image into tensor [B=1, T=1, C=3, H=self.img_size, W=self.img_size] on device.
        """
        if img_bgr is None:
            raise ValueError("Provided image is None")

        if getattr(self, "_use_raw_rgb_255", False):
            # Callers pass RGB frames in [0, 255]; EncPredWM.encode divides by 255.0 and applies ImageNet transform
            img_resized = cv2.resize(img_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(img_resized).float().to(self.device)
            return tensor.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)

        # Preserve calibrated DINO-WM baseline preprocessing
        if len(img_bgr.shape) == 3 and img_bgr.shape[2] == 3:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img_bgr

        img_resized = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(img_resized).float().to(self.device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
        tensor = (tensor - 0.5) / 0.5
        return tensor

    def encode_frame(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Takes [1, 1, 3, 224, 224] -> returns [1, 1, 1, 16, 16, 384] representation."""
        with torch.no_grad():
            return self.model.encode(img_tensor)

    def predict_next_latent(self, z_curr: torch.Tensor, action_7d: np.ndarray) -> torch.Tensor:
        """
        Autoregressively predicts next latent state using ViTPredictor unroll:
        \\hat{z}_{t+1} = WorldModel(z_t, a_t)
        Returns:
            \\hat{z}_{t+1}: [1, 1, 1, 16, 16, 384]
        """
        with torch.no_grad():
            act_tensor = torch.from_numpy(action_7d).float().to(self.device).view(1, 1, 7)
            pred_seq = self.model.unroll(z_curr, act_tensor)
            return pred_seq[1:2]

    def step(
        self,
        current_obs_rgb: np.ndarray,
        current_robot_pose: np.ndarray,
        ref_curr_rgb: np.ndarray,
        ref_target_rgb: np.ndarray,
        retarget_goal: bool = True,
        return_info: bool = False,
    ) -> Tuple[Any, ...]:
        """
        Executes a single closed-loop perception, prediction verification, and visual planning step.
        Returns:
            (action_7d, active_goal_latent, latent_l1_dist, advance, reason [, retarget_info])
        """
        self.step_count += 1
        
        with torch.no_grad():
            # 1. Preprocess and encode current observation and target reference goal
            t_curr = self.preprocess_image(current_obs_rgb)
            t_goal = self.preprocess_image(ref_target_rgb)

            z_curr = self.encode_frame(t_curr)  # [1, 1, 1, 16, 16, 384]
            z_goal = self.encode_frame(t_goal)  # [1, 1, 1, 16, 16, 384]
            self.current_latent = z_curr

            # 2. Evaluate World Model 1-Step Prediction Error: ||\\hat{z}_t - z_t||_1
            pred_error = None
            if self.last_predicted_latent is not None:
                pred_error = torch.mean(torch.abs(self.last_predicted_latent - z_curr)).item()
                self.last_prediction_error = pred_error
                logger.info(
                    f"🔮 [WORLD MODEL] Prediction Error (Step {self.step_count - 1} -> {self.step_count}): "
                    f"||\\hat{{z}}_t - z_t||_1 = {pred_error:.6f}"
                )

            # 3. Ensure reference bottle token is anchored to demonstration
            if self.retargeter.ref_bottle_token is None:
                t_ref_0 = self.preprocess_image(ref_curr_rgb)
                z_ref_0 = self.encode_frame(t_ref_0)
                self.retargeter.initialize_reference(z_ref_0, z_live=z_curr)

            # 4. Spatially retarget goal latent via DINOv2 Latent Patch Attention
            if retarget_goal:
                z_target, retarget_info = self.retargeter.retarget_goal_latent(z_goal, z_curr)
            else:
                z_target = z_goal
                sim_map, (live_r, live_c), max_sim = self.retargeter.compute_similarity_map(z_curr)
                retarget_info = {
                    "ref_bottle_patch": self.retargeter.ref_patch_coords,
                    "live_bottle_patch": (live_r, live_c),
                    "patch_delta": (live_r - self.retargeter.ref_patch_coords[0], live_c - self.retargeter.ref_patch_coords[1]),
                    "cosine_similarity": float(max_sim),
                    "sim_map": sim_map.detach().cpu().numpy(),
                }

            retarget_info["prediction_error"] = pred_error
            self.last_retarget_info = retarget_info
            self.active_goal_latent = z_target

            # 5. Compute latent L1 distance to retargeted goal
            target_enc = z_target[:, 0]  # [1, 1, 16, 16, 384]
            dist = torch.mean(torch.abs(z_curr[:, 0] - target_enc)).item()

            # 6. Formulate MPC Objective (L2 representation distance matching DROID training)
            from evals.simu_env_planning.planning.planning.objectives import ReprTargetDistMPCObjective
            objective = ReprTargetDistMPCObjective(cfg={}, target_enc=target_enc, sum_all_diffs=False)
            self.planner.set_objective(objective)

            # 7. Plan optimal action trajectory with CEM
            res = self.planner.plan(z_curr)
            planned_action = res.actions[0].cpu().numpy().copy()

            # 8. Record World Model 1-step prediction \\hat{z}_{t+1} for next step verification
            self.last_predicted_latent = self.predict_next_latent(z_curr, planned_action)

            advance = dist <= self.l1_threshold
            err_str = f" | WMErr={pred_error:.4f}" if pred_error is not None else ""
            reason = f"L1={dist:.4f} (thresh={self.l1_threshold:.2f}){err_str}"

            if return_info:
                return planned_action, z_target, dist, advance, reason, retarget_info
            return planned_action, z_target, dist, advance, reason

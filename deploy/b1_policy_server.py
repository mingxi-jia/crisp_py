#!/usr/bin/env python3
"""Policy server for the B1 baseline (DP3-style point cloud + in-hand image diffusion policy, gazing_policy repo)
trained on the real candy shards. Speaks the sphere server's protocol, so deploy/deploy_sphere.py drives it unchanged:

    python -m deploy.b1_policy_server --config config/policy_deploy/candy2ha_b1_dp3.yaml          # port 8001
    python -m deploy.b1_policy_server --config config/policy_deploy/candy2ha_b1_dp3.yaml --smoke  # load, time, exit
    python -m deploy.deploy_sphere    --config config/policy_deploy/candy2ha_b1_dp3.yaml --dry-run --max-steps 30

The request is the sphere server's (deploy/sphere_policy_server.py: side_rgb / side_depth / side_K / side_E /
side_valid, wrist_rgb / has_wrist, eef_pos / eef_quat / gripper_cmd), i.e. exactly one tick of the egoNPC shard the
training data was converted from. This file repeats that conversion (gazing_policy scripts/b1candy/real_shard_to_b1.py)
on it and un-anchors the output as scripts/b1candy/eval_b1_real.py does:

    full_pcd                  the valid side cameras' depth (> 5 cm) back-projected into W, cropped to `bbox`,
                              farthest-point sampled to `points` (robotool.foveated_pcd.fps_downsample), colours rgb
    robot0_eye_in_hand_image  the 224 wrist image resized to 128 (INTER_AREA); zeros when has_wrist is 0 (how the human
                              half of the training data looked)
    robot0_eef_pos / _quat    the in-hand camera pose in W at ticks t-1, t (as the sphere policy)
    robot0_gripper_openness   closedness = (gripper_cmd + 1) / 2
    output                    action_pred (16, 10), anchored on the tick-t pose -> absolute in-hand camera poses
                              [pos, rot6d, grip (+1 closed)]; row k is the pose at tick t + k, so `action` = rows 0..7
                              (row 0 = now, which the client skips), the sphere server's convention.

ONE APPROXIMATION: training saw the cloud and the in-hand image of BOTH ticks t-1 and t. A request carries only the
current frames (the client fetches cameras once per chunk), so both observation steps get the current ones; the two
poses and gripper values are the real ones.

Sampler: the checkpoint trained and was evaluated with DDPM, 100 steps (~0.45 s per chunk on the RTX 4090). The
config's `sampler: {type: ddim, steps: 10}` swaps in DDIM on the same noise schedule (~10x faster; not what the
offline numbers were measured with).

UMI BASELINE (task candy_robot_umi: in-hand RGB only, CLIP ViT-B/16; real_shard_to_b1.py --umi). Same server, picked
from the checkpoint (no full_pcd key). The request's side cameras are ignored; the observation is

    robot0_eye_in_hand_image             the 224 wrist image as sent (the shard's own resolution); has_wrist must be 1
    robot0_eef_pos / _rot_axis_angle     the poses of ticks t-1, t RELATIVE to tick t (R_t^T (p - p_t), R_t^T R as 6D)
    robot0_eef_rot_axis_angle_wrt_start  R_start^T R as 6D; R_start = the pose at the first request after a reset
                                         (training: the episode's first frame)
    robot0_gripper_openness              closedness, as above
    output                               anchored on the tick-t pose IN ITS OWN AXES (obs_anchored_frame gripper)

The request may carry wrist_rgb_prev, the in-hand image of tick t-1 (the client sends it with `wrist_history: true`);
without it both observation steps get the current image. The encoder's random crop and
colour jitter run at inference too, as in the training code's own evaluation.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from deploy import sphere_policy_server as sps  # noqa: E402  (request contract, dummy request)

SIZE, N_OBS = sps.SIZE, sps.N_OBS
BBOX = (0.15, 0.95, -0.45, 0.45, -0.02, 0.50)      # real_shard_to_b1.py --bbox default (W, m)
logger = logging.getLogger("b1_server")


def cloud_from_request(r: dict, bbox=BBOX, min_depth: float = 0.05):
    """(points [N,3] in W, colours [N,3] in [0,1]) of every valid side camera, cropped to bbox (real_shard_to_b1.cloud)."""
    P, C = [], []
    for c in range(r["side_depth"].shape[0]):
        if r["side_valid"][c] <= 0.5:
            continue
        d, K, E = r["side_depth"][c], r["side_K"][c].astype(np.float64), r["side_E"][c].astype(np.float64)
        v, u = np.nonzero(d > min_depth)
        z = d[v, u].astype(np.float64)
        x = np.stack([(u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z], 1) @ E[:3, :3].T + E[:3, 3]
        P.append(x.astype(np.float32))
        C.append(np.moveaxis(r["side_rgb"][c], 0, -1)[v, u])
    if not P:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    P, C = np.concatenate(P), np.concatenate(C)
    m = ((P[:, 0] >= bbox[0]) & (P[:, 0] <= bbox[1]) & (P[:, 1] >= bbox[2]) & (P[:, 1] <= bbox[3])
         & (P[:, 2] >= bbox[4]) & (P[:, 2] <= bbox[5]))
    return P[m], C[m]


def wrist128(wrist_rgb: np.ndarray, size: int) -> np.ndarray:
    """float [0,1] 3x224x224 -> float [0,1] 3 x size x size, through uint8 + INTER_AREA as the converter."""
    import cv2

    im = np.clip(np.rint(np.moveaxis(wrist_rgb, 0, -1) * 255.0), 0, 255).astype(np.uint8)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return np.moveaxis(im, -1, 0).astype(np.float32) / 255.0


def load_policy(ckpt_path: str, code: str, device: str = "cuda"):
    import dill
    import hydra
    import torch

    code = os.path.realpath(code)
    if not os.path.isdir(os.path.join(code, "diffusion_policy")):
        raise FileNotFoundError(f"{code} is not a gazing_policy checkout (no diffusion_policy/)")
    if code not in sys.path:
        sys.path.insert(0, code)
    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    cfg = payload["cfg"]
    enc = cfg.policy.get("obs_encoder")
    if enc is not None and enc.get("pretrained"):      # the weights come from the checkpoint: no hub download
        from omegaconf import open_dict

        with open_dict(cfg):
            enc.pretrained = False
    policy = hydra.utils.instantiate(cfg.policy)
    key = "ema_model" if cfg.training.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][key], strict=True)
    try:
        epoch = int(dill.loads(payload["pickles"]["epoch"]))
    except Exception:
        epoch = None
    del payload
    policy.to(device).eval()
    return policy, cfg, key, epoch


class B1ServerPolicy:
    """The openpi BasePolicy surface (infer, reset, metadata) around the B1 diffusion policy."""

    def __init__(self, ckpt_path: str, code: str, device: str = "cuda", calib_hash: str | None = None,
                 seed: int | None = None, n_side: int = 3, bbox=BBOX, sampler: dict | None = None):
        import torch

        self.device = torch.device(device)
        self.policy, self.cfg, self.weights, self.epoch = load_policy(ckpt_path, code, device)
        sm = self.cfg.task.shape_meta
        assert int(self.cfg.n_obs_steps) == N_OBS, self.cfg.n_obs_steps
        ds = self.cfg.task.dataset
        ds = ds.primary_dataset if "primary_dataset" in ds else ds
        assert bool(self.cfg.task.abs_action) and bool(ds.obs_anchored_action), \
            "this server un-anchors obs-anchored absolute actions (eval_b1_real.py); the checkpoint is something else"
        assert tuple(sm.action.shape) == (10,), sm.action.shape
        self.anchor_frame = str(ds.get("obs_anchored_frame", "world"))
        self.umi = "full_pcd" not in sm.obs
        if self.umi:
            want = {"robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_rot_axis_angle",
                    "robot0_eef_rot_axis_angle_wrt_start", "robot0_gripper_openness"}
            assert set(sm.obs.keys()) == want, f"not the UMI candy observation: {sorted(sm.obs.keys())}"
            assert int(sm.obs.robot0_eye_in_hand_image.shape[-1]) == SIZE, sm.obs.robot0_eye_in_hand_image.shape
        self.points = 0 if self.umi else int(sm.obs.full_pcd.shape[0])
        self.wrist_size = int(sm.obs.robot0_eye_in_hand_image.shape[-1])
        self._start_R = None
        self.bbox = tuple(float(b) for b in bbox)
        self.n_side, self.seed = int(n_side), seed
        sampler = dict(sampler or {})
        kind = str(sampler.get("type", "ddpm")).lower()
        if kind == "ddim":
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler

            old = self.policy.noise_scheduler.config
            self.policy.noise_scheduler = DDIMScheduler(
                num_train_timesteps=old.num_train_timesteps, beta_start=old.beta_start, beta_end=old.beta_end,
                beta_schedule=old.beta_schedule, clip_sample=old.clip_sample, prediction_type=old.prediction_type,
                set_alpha_to_one=True, steps_offset=0)
            self.policy.num_inference_steps = int(sampler.get("steps", 10))
        elif kind == "ddpm":
            if "steps" in sampler:
                self.policy.num_inference_steps = int(sampler["steps"])
        else:
            raise ValueError(f"sampler.type {kind!r}: ddpm or ddim")
        from diffusion_policy.common import gripper_centric_space as gcs

        self._gcs, self._unanchor = gcs, gcs.unanchor_actions_from_obs
        if not self.umi:
            from robotool.foveated_pcd import fps_downsample

            self._fps = fps_downsample
        self._metadata = {
            "policy": "sphere",            # the wire protocol (deploy/sphere/policy.py checks this)
            "model": "b1_umi" if self.umi else "b1_dp3",
            "target": str(self.cfg.policy._target_),
            "checkpoint": os.path.abspath(ckpt_path),
            "code": os.path.realpath(code),
            "weights": self.weights,
            "epoch": self.epoch,
            "task": str(self.cfg.task.name),
            "instruction": None,
            "wrist_history": self.umi,
            "instruction_source": None,
            "language": False,
            "n_obs_steps": N_OBS,
            "n_action_steps": 8,
            "horizon": int(self.cfg.horizon),
            "n_side": self.n_side,
            "action_frame": f"obs_anchored_{self.anchor_frame}",
            "vit_drop": 0.0,
            "points": self.points,
            "bbox": list(self.bbox),
            "sampler": f"{kind}{int(self.policy.num_inference_steps)}",
            "calib_hash": calib_hash,
        }
        self.n_inferences = 0
        self.last_points_in_bbox = None

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def reset(self):
        self.policy.reset()
        self._start_R = None        # UMI: the next request's pose is the episode start

    def to_obs_umi(self, r: dict) -> dict:
        import torch

        if r["has_wrist"][0] <= 0.5:
            raise ValueError("this UMI checkpoint sees only the in-hand camera: it cannot be dropped")
        self.last_points_in_bbox = 0
        R = self._gcs.quat_xyzw_to_matrix(r["eef_quat"].astype(np.float64))        # [2,3,3]
        if self._start_R is None:
            self._start_R = R[-1].copy()
        pos, rot = self._gcs.relativize_to_latest_R(r["eef_pos"].astype(np.float64), R)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)
        return {
            "robot0_eye_in_hand_image": t(np.stack([r.get("wrist_rgb_prev", r["wrist_rgb"]), r["wrist_rgb"]])[None]),
            "robot0_eef_pos": t(pos[None]),                                                   # [1,2,3], last row 0
            "robot0_eef_rot_axis_angle": t(rot[None]),                                        # [1,2,6]
            "robot0_eef_rot_axis_angle_wrt_start": t(self._gcs.wrt_start_from_R(self._start_R, R)[None]),
            "robot0_gripper_openness": t(((r["gripper_cmd"] + 1.0) / 2.0)[None, :, None]),    # closedness
        }

    def to_obs(self, r: dict) -> dict:
        import torch

        if self.umi:
            return self.to_obs_umi(r)
        P, C = cloud_from_request(r, self.bbox)
        self.last_points_in_bbox = int(len(P))
        if len(P) < 200:
            raise ValueError(f"only {len(P)} depth points inside the workspace box {self.bbox}: the policy would see "
                             "(almost) nothing. Check the side cameras' depth and table_z.")
        pcd = self._fps(P, C, self.points)                                   # [points, 6]
        wrist = (wrist128(r["wrist_rgb"], self.wrist_size) if r["has_wrist"][0] > 0.5
                 else np.zeros((3, self.wrist_size, self.wrist_size), np.float32))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)
        return {
            "full_pcd": t(np.repeat(pcd[None, None], N_OBS, 1)),                    # [1,2,N,6]
            "robot0_eye_in_hand_image": t(np.repeat(wrist[None, None], N_OBS, 1)),  # [1,2,3,128,128]
            "robot0_eef_pos": t(r["eef_pos"][None]),                                # [1,2,3]
            "robot0_eef_quat": t(r["eef_quat"][None]),                              # [1,2,4] xyzw
            "robot0_gripper_openness": t(((r["gripper_cmd"] + 1.0) / 2.0)[None, :, None]),   # closedness
        }

    def infer(self, obs: dict) -> dict:
        import torch
        from scipy.spatial.transform import Rotation

        if obs.get("reset"):
            self.reset()
            return {"reset": True}
        if obs.get("instruction"):
            raise ValueError("the request carries an instruction but this checkpoint has no text encoder")
        r = sps.validate_request(obs, self.n_side)
        if self.umi and obs.get("wrist_rgb_prev") is not None:      # the in-hand image of tick t-1 (config wrist_history)
            r["wrist_rgb_prev"] = sps._arr(obs, "wrist_rgb_prev", (3, SIZE, SIZE), 0.0, 1.0)
        start = time.perf_counter()
        batch = self.to_obs(r)
        prep_ms = (time.perf_counter() - start) * 1000.0
        if self.seed is not None:
            torch.manual_seed(self.seed + self.n_inferences)
        with torch.no_grad():
            pred = self.policy.predict_action(batch)["action_pred"][0].float().cpu().numpy()
        self.n_inferences += 1
        R_now = Rotation.from_quat(r["eef_quat"][-1].astype(np.float64)).as_matrix()
        ab = self._unanchor(pred, r["eef_pos"][-1].astype(np.float64), R_now,
                            frame=self.anchor_frame).astype(np.float64)   # (16, 10) absolute
        if not np.all(np.isfinite(ab)):
            raise RuntimeError("policy returned non-finite actions")
        k0 = N_OBS - 2                       # row k0 + k = the pose at tick t + k (eval_b1_real.py)
        ms = (time.perf_counter() - start) * 1000.0
        return {"action": ab[k0:k0 + 8], "action_pred": ab, "infer_ms": ms, "prep_ms": prep_ms,
                "points_in_bbox": self.last_points_in_bbox}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None, help="checkpoint (default: the config's)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None, help="seed the sampler per inference (reproducible plans)")
    p.add_argument("--warmup-rounds", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="load, run the warm-up, print timings and exit (no server)")
    args = p.parse_args()
    import yaml

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    if conf.get("server") != "b1":
        raise SystemExit(f"{args.config} is not a B1 config (server: b1); use deploy.sphere_policy_server")
    from deploy.sphere.preprocess import calib_hash

    b1 = conf.get("b1") or {}
    policy = B1ServerPolicy(args.ckpt or os.path.join(REPO, conf["checkpoint"]), os.path.join(REPO, conf["code"]),
                            args.device, calib_hash=calib_hash(),
                            seed=args.seed, n_side=len(conf["side_cameras"]), bbox=b1.get("bbox", BBOX),
                            sampler=b1.get("sampler"))
    logger.info("metadata: %s", policy.metadata)
    for i in range(max(0, args.warmup_rounds)):
        out = policy.infer(sps.dummy_request(n_side=policy.n_side))
        logger.info("warm-up %d: %.0f ms (prep %.0f ms), action %s", i, out["infer_ms"], out["prep_ms"], out["action"].shape)
    policy.reset()
    if args.smoke:
        outs = [policy.infer(sps.dummy_request(n_side=policy.n_side)) for _ in range(5)]
        print(f"smoke ok ({policy.metadata['model']}): {policy.n_side} side cameras, action (8, 10), sampler {policy.metadata['sampler']}; "
              f"infer ms {np.round([o['infer_ms'] for o in outs], 1).tolist()} (cloud prep {outs[-1]['prep_ms']:.0f} ms)")
        return
    if sps.OPENPI_SRC not in sys.path:
        sys.path.insert(0, sps.OPENPI_SRC)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    logger.info("serving on %s:%d", args.host, args.port)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()

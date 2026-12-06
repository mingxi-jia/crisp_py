#!/usr/bin/env python3
"""Policy server for the egoNPC sphere policy (Vla1Policy, party_host).

Loads a TrainFlowWorkspace checkpoint from third_party/egoNPC and serves it on
openpi's websocket protocol, so the robot side talks to it with the same
openpi_client it uses for pi0.5. Run it from the repo root, in an env with
torch + healpy + pytorch3d + timm + hydra + dill (ros_env has them):

    python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_setfrz.yaml
    python -m deploy.sphere_policy_server --ckpt <path> --port 8001

The server is a thin tensor wrapper. All preprocessing (undistortion, the
224 squeeze, K and E in the table frame W) happens on the client in
deploy/sphere/preprocess.py; this file only checks that what arrives looks
like what the policy was trained on, adds the batch and time dimensions, and
runs predict_action.

Instruction (checkpoints trained with language). In order of precedence:
    the request's `instruction` string  (the client's --instruction: one run, no server restart)
    --instruction / the config's `instruction:`  (this server's default)
    the checkpoint's own fixed training instruction (single-task fine-tunes, e.g. candy)
A checkpoint trained on per-episode instructions (the DROID / RH20T pretraining) has no fixed one, so one of the
first two must be given. The response echoes the text used.

Request (numpy, no batch dimension)
-----------------------------------
    side_rgb      (S, 3, 224, 224) float32  RGB in [0, 1]; slots in training order (party_host: cam1, cam3)
    side_depth    (S, 224, 224)    float32  metres, z-depth, 0 = invalid
    side_K        (S, 3, 3)                 intrinsics of the 224 image
    side_E        (S, 4, 4)                 camera -> W, OpenCV axes
    side_valid    (S,)                      1 = use this camera, 0 = masked out of the model
S is the checkpoint's own side-camera count (task.dataset.max_side): 2 for
party_host and coffee, 3 for pod (cam1, cam2, cam3). The metadata reports it as n_side.
    wrist_rgb     (3, 224, 224)    float32  RGB in [0, 1], centred-principal-point undistort
    has_wrist     (1,)                      1 = use the wrist camera, 0 = masked out of the model
    side_body     (S, 224, 224)             only for a checkpoint trained with policy.vit_drop (metadata vit_drop > 0), and
                                            then required: 1 = this pixel was the robot's body (valid depth that the robot
                                            mask removed). Patches that are mostly body are dropped inside the image encoder.
    eef_pos       (2, 3)                    cam4 position in W [m], steps [t-1, t]
    eef_quat      (2, 4)                    cam4 orientation in W, x y z w
    gripper_cmd   (2,)                      +1 closed / -1 open, steps [t-1, t]
or {"reset": true} to clear the policy's per-rollout state.

Response
--------
    action        (8, 10)   absolute cam4 poses in W: pos, rot6d (rows), grip (>0 close)
    action_pred   (16, 10)  the whole horizon; action == action_pred[1:9]
    infer_ms      float
"""

import argparse
import logging
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EGONPC = os.path.join(REPO, "third_party", "egoNPC")   # default egoNPC checkout; a config's `egonpc` overrides it
SMOLVLM_DIR = os.environ.get("SMOLVLM_DIR", "/media/mingxi/daaata1/sphere_ckpts/hf_models/SmolVLM2-500M-Video-Instruct")
PALIGEMMA_TOKENIZER = os.path.join(
    os.environ.get("OPENPI_DATA_HOME", os.path.expanduser("~/.cache/openpi")),
    "big_vision", "paligemma_tokenizer.model")
OPENPI_SRC = os.path.join(REPO, "third_party", "openpi", "src")

N_SIDE = 2                     # the default side-camera count; a checkpoint's max_side overrides it
SIZE = 224
N_OBS = 2

logger = logging.getLogger("sphere_server")


# ---------------------------------------------------------------- validation
def _arr(req, key, shape, lo=None, hi=None):
    if key not in req:
        raise ValueError(f"missing key {key!r}")
    a = np.asarray(req[key], dtype=np.float32)
    if a.shape != shape:
        raise ValueError(f"{key}: expected shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{key}: contains NaN/inf")
    if lo is not None and a.min() < lo:
        raise ValueError(f"{key}: min {a.min():.4g} < {lo}")
    if hi is not None and a.max() > hi:
        raise ValueError(f"{key}: max {a.max():.4g} > {hi}")
    return a


def validate_request(req: dict, n_side: int = N_SIDE, body: bool = False) -> dict:
    """Check a request against the training contract; return float32 arrays.

    Loud on purpose: every check here is a mistake that would otherwise run
    silently and produce a plausible-looking but wrong action.
    """
    out = {
        "side_rgb": _arr(req, "side_rgb", (n_side, 3, SIZE, SIZE), 0.0, 1.0),
        # 20 m is far beyond max_depth 1.5: anything larger is millimetres.
        "side_depth": _arr(req, "side_depth", (n_side, SIZE, SIZE), 0.0, 20.0),
        "side_K": _arr(req, "side_K", (n_side, 3, 3)),
        "side_E": _arr(req, "side_E", (n_side, 4, 4)),
        "side_valid": _arr(req, "side_valid", (n_side,), 0.0, 1.0),
        "wrist_rgb": _arr(req, "wrist_rgb", (3, SIZE, SIZE), 0.0, 1.0),
        "has_wrist": _arr(req, "has_wrist", (1,), 0.0, 1.0),
        "eef_pos": _arr(req, "eef_pos", (N_OBS, 3), -5.0, 5.0),
        "eef_quat": _arr(req, "eef_quat", (N_OBS, 4), -1.0001, 1.0001),
        "gripper_cmd": _arr(req, "gripper_cmd", (N_OBS,), -1.0, 1.0),
    }
    if body:
        if "side_body" not in req:
            raise ValueError("missing key 'side_body': this checkpoint trained with vit_drop (body patches dropped inside "
                             "the image encoder); use a config with robot_mask.attention_mask: true")
        out["side_body"] = _arr(req, "side_body", (n_side, SIZE, SIZE), 0.0, 1.0)
    if out["side_valid"].max() <= 0.5 and out["has_wrist"][0] <= 0.5:
        raise ValueError("side_valid and has_wrist mask every camera: the policy would see nothing")
    if out["side_depth"].max() > 3.0:
        raise ValueError(
            f"side_depth max {out['side_depth'].max():.2f} m: depth beyond "
            f"max_depth (1.5 m) should already be zero. Metres, not mm?")
    for j in range(n_side):
        E = out["side_E"][j]
        if not np.allclose(E[3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError(f"side_E[{j}] last row is {E[3]}, not [0 0 0 1]")
        if not np.allclose(E[:3, :3] @ E[:3, :3].T, np.eye(3), atol=1e-3):
            raise ValueError(f"side_E[{j}] rotation is not orthonormal")
        K = out["side_K"][j]
        if not (50 < K[0, 0] < 1000 and 0 < K[0, 2] < SIZE and 0 < K[1, 2] < SIZE):
            raise ValueError(f"side_K[{j}] does not look like a 224x224 K: {K.tolist()}")
    n = np.linalg.norm(out["eef_quat"], axis=-1)
    if not np.allclose(n, 1.0, atol=1e-3):
        raise ValueError(f"eef_quat norms {n}, expected unit quaternions")
    return out


def to_obs(req: dict, device, instruction_ids=None, n_side: int = N_SIDE, body: bool = False) -> dict:
    """Validated request -> the batched obs dict predict_action takes.

    Shapes follow rh20t_dataset.item after collate, B = 1:
    images take one time step (only [:, -1] is read), poses and the gripper
    take N_OBS. instruction_ids (L,), if the policy uses language, becomes
    [1,N_OBS,L] as the dataset repeats it per obs step.
    """
    import torch

    r = validate_request(req, n_side, body)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(device)
    obs = {
        "agentview_image": t(r["side_rgb"][None, None]),            # [1,1,2,3,224,224]
        "agentview_depth": t(r["side_depth"][None, None]),          # [1,1,2,224,224]
        "agentview_extrinsic": t(r["side_E"][None, None]),          # [1,1,2,4,4]
        "agentview_intrinsic": t(r["side_K"][None, None]),          # [1,1,2,3,3]
        "agentview_valid": t(r["side_valid"][None, None]),          # [1,1,2]
        "robot0_eye_in_hand_image": t(r["wrist_rgb"][None, None]),  # [1,1,3,224,224]
        "has_wrist": t(r["has_wrist"][None]),                       # [1,1]
        "robot0_eef_pos": t(r["eef_pos"][None]),                    # [1,2,3]
        "robot0_eef_quat": t(r["eef_quat"][None]),                  # [1,2,4]
        "gripper_cmd": t(r["gripper_cmd"][None, :, None]),          # [1,2,1]
    }
    if body:
        obs["agentview_body"] = t(r["side_body"][None, None])       # [1,1,S,224,224], as rh20t_dataset's side_body
    if instruction_ids is not None:
        ids = np.repeat(np.asarray(instruction_ids, np.int64)[None, None], N_OBS, 1)
        obs["instruction_ids"] = torch.from_numpy(ids).to(device)
    return obs


# ---------------------------------------------------------------- loading
def load_policy(ckpt_path: str, device: str = "cuda", egonpc: str = EGONPC):
    """Build Vla1Policy (or a subclass, e.g. P5sPolicy) from the checkpoint's own cfg and load the EMA weights.

    egonpc is the egoNPC checkout whose code defines the checkpoint's classes
    (a newer checkout loads older checkpoints; the reverse fails on unknown
    constructor arguments). Same steps as npc/scripts/eval_rh20t_traj.py,
    plus what only matters off the training cluster:
      - pretrained=False: the ResNet weights come from the checkpoint, so do
        not ask timm to download ImageNet ones first.
        (wristpm: the same for its point-map encoder copy, which ignores
        that flag; timm.create_model is wrapped while the policy is built.)
      - read_camera is stubbed: the constructor opens the training shard on
        /oscar for a default agentview K/E. Those buffers are overwritten by
        load_state_dict and unused when the obs carry per-camera K/E.
      - p5s: pi05_weights (pi05_base on /oscar) is skipped, since the checkpoint
        overwrites every weight, and pi05_tokenizer points at the local openpi
        cache (only the prompt's length and ids are read from it).
    """
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf

    egonpc = os.path.abspath(egonpc)
    if any(p != egonpc and os.path.basename(p).startswith("egoNPC") for p in sys.path):
        raise RuntimeError(f"another egoNPC checkout is already on sys.path; cannot load {egonpc}")
    if egonpc not in sys.path:
        sys.path.insert(0, egonpc)
    # A language checkpoint loads SigLIP's tokenizer and text tower from the
    # Hugging Face cache; no network dependency at deploy time.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    import npc.policy.base_flow_policy as bfp
    bfp.read_camera = lambda _path: (np.eye(3), np.eye(4))

    logger.info("loading %s", ckpt_path)
    # mmap: the file is 3.2 GB, mostly optimizer state that is never touched.
    payload = torch.load(ckpt_path, pickle_module=dill, map_location="cpu",
                         weights_only=False, mmap=True)
    cfg = payload["cfg"]
    cfg.policy.pretrained = False
    if "pi05_weights" in cfg.policy:
        # pi05_base (on /oscar) is only an initialisation; the checkpoint overwrites every weight (strict load below).
        cfg.policy.pi05_weights = None
    if "pi05_tokenizer" in cfg.policy:      # p5s only; vla1 with the pi0.5 image encoder (DROID simple_ours L) has none
        if not os.path.exists(PALIGEMMA_TOKENIZER):
            raise FileNotFoundError(f"p5s needs the PaliGemma tokenizer at {PALIGEMMA_TOKENIZER} "
                                    "(openpi downloads it on first use; set OPENPI_DATA_HOME if it lives elsewhere)")
        cfg.policy.pi05_tokenizer = PALIGEMMA_TOKENIZER
    if "smolvlm_weights" in cfg.policy:
        # SmolVLM2 simple_ours (npc.policy.smolray_policy): the policy is built from the SmolVLM2 model folder and
        # the instruction is tokenised with its tokenizer; the run's folder is on /oscar. cfg.text_encoder,
        # cfg.task.dataset.text_tokenizer and cfg.policy.smolvlm_weights all interpolate this key.
        if not os.path.isdir(SMOLVLM_DIR):
            raise FileNotFoundError(f"this checkpoint needs the SmolVLM2-500M-Video-Instruct folder at {SMOLVLM_DIR} "
                                    "(set SMOLVLM_DIR if it lives elsewhere)")
        cfg.policy.smolvlm_weights = SMOLVLM_DIR       # (the saved config holds resolved /users/... paths)
        cfg.policy.text_encoder = SMOLVLM_DIR
        cfg.task.dataset.text_tokenizer = SMOLVLM_DIR
        for k in ("smolvlm_dir", "text_encoder"):
            if k in cfg:
                cfg[k] = SMOLVLM_DIR
    if "clip_weights" in cfg.policy:
        # 3D Diffuser Actor (npc.policy.da3d): the frozen CLIP RN50 file lives on /oscar; the checkpoint holds those
        # weights too (strict load below). Its position bounds were computed from the training data at train time
        # and are restored from the checkpoint as well; checked after the load.
        cfg.policy.clip_weights = None
    # wristpm (point-map baseline): its point-map encoder is a second copy of the image encoder that the egoNPC code
    # always builds with pretrained=True (a hub download). Its weights are in the checkpoint (strict load below), so
    # build it empty. Limited to this arm: other arms may build encoders whose weights are not in the checkpoint.
    create_model = None
    if cfg.policy.get("vla_space") == "wristpm":
        import timm
        create_model = timm.create_model
        timm.create_model = lambda *a, **k: create_model(*a, **{**k, "pretrained": False})
    try:
        policy = hydra.utils.instantiate(cfg.policy)
    finally:
        if create_model is not None:
            timm.create_model = create_model
    key = "ema_model" if cfg.training.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][key], strict=True)
    if hasattr(policy, "bounds_ok") and float(policy.bounds_ok) < 0.5:
        raise RuntimeError("3DDA checkpoint carries placeholder position bounds; it cannot produce metric actions")
    try:
        epoch = int(dill.loads(payload["pickles"]["epoch"]))
    except Exception:
        epoch = None
    del payload
    policy.to(device).eval()
    policy.reset()
    return policy, cfg, key, epoch


def load_instruction(cfg, default: str | None = None):
    """(default text, its source, tokenizer); (None, None, None) for a checkpoint without language.

    default (the config's `instruction:` / --instruction) overrides the checkpoint's fixed training instruction.
    A checkpoint trained on per-episode instructions has none: the text is then None and every request must
    carry its own.
    """
    if not cfg.policy.get("text_encoder"):
        if default:
            raise ValueError("an instruction was given but this checkpoint has no text encoder")
        return None, None, None
    from npc.common.instruction import Tokenizer

    tok = Tokenizer(cfg.task.dataset.text_tokenizer)
    if default:
        return str(default), "config", tok
    text = cfg.task.dataset.get("instruction")
    return (str(text), "checkpoint", tok) if text else (None, None, tok)


class SphereServerPolicy:
    """The openpi BasePolicy surface (infer, reset, metadata) around Vla1Policy."""

    def __init__(self, ckpt_path: str, device: str = "cuda", calib_hash: str | None = None,
                 seed: int | None = None, egonpc: str = EGONPC, instruction: str | None = None,
                 tcp_mount: np.ndarray | None = None):
        import torch

        self.device = torch.device(device)
        self.policy, self.cfg, self.weights, self.epoch = load_policy(ckpt_path, device, egonpc)
        self.instruction, self.instruction_source, self.tokenizer = load_instruction(self.cfg, instruction)
        self.seed = seed
        p = self.cfg.policy
        # TCP-frame checkpoints (mount_mode obs, DROID simple_ours_smolvlm_tcp): the policy's poses and actions are the
        # TCP's, and it takes the in-hand camera's pose in the TCP frame as an input. Requests and replies stay
        # in-hand camera poses (as for every other checkpoint); the conversion is done here with tcp_mount, the
        # camera's pose (OpenCV axes) in the policy's TCP frame: T_tcp = T_cam @ inv(tcp_mount).
        self.tcp_mount = None
        if p.get("mount_mode") == "obs":
            if tcp_mount is None:
                raise ValueError("this checkpoint works in the TCP frame (mount_mode obs): it needs the in-hand "
                                 "camera's pose in the TCP frame (tcp_mount)")
            self.tcp_mount = np.asarray(tcp_mount, np.float64).reshape(4, 4)
        assert p.n_obs_steps == N_OBS, p.n_obs_steps
        self.n_side = int(self.cfg.task.dataset.max_side)
        self.vit_drop = float(p.get("vit_drop", 0.0) or 0.0)
        self._metadata = {
            "policy": "sphere",
            "target": str(p._target_),
            "checkpoint": os.path.abspath(ckpt_path),
            "egonpc": os.path.abspath(egonpc),
            # (a 3DDA config inherits the vla1 keys, vla_space included, and ignores them)
            "vla_space": "da3d" if str(p._target_).endswith("DiffuserActorPolicy") else str(p.get("vla_space", "sphere")),
            "hp_nside": int(p.get("hp_nside", 32)),
            "weights": self.weights,
            "epoch": self.epoch,
            "task": str(self.cfg.task_name),
            "instruction": self.instruction,
            "instruction_source": self.instruction_source,   # checkpoint | config | None (each request must send one)
            "language": self.tokenizer is not None,
            "n_obs_steps": int(p.n_obs_steps),
            "n_action_steps": int(p.n_action_steps),
            "horizon": int(p.horizon),
            "n_side": self.n_side,
            "projection": str(p.projection),
            "action_frame": str(p.action_frame),
            "vit_drop": self.vit_drop,
            "workspace": [list(map(float, v)) for v in p.workspace],
            "calib_hash": calib_hash,
        }
        self.n_inferences = 0

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def reset(self):
        self.policy.reset()

    def instruction_for(self, obs: dict):
        """(text, token ids) for this request: its own `instruction`, else the server's default."""
        text = obs.get("instruction")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"instruction must be a string, got {type(text).__name__}")
        text = (text or "").strip() or None
        if self.tokenizer is None:
            if text:
                raise ValueError("the request carries an instruction but this checkpoint has no text encoder")
            return None, None
        text = text or self.instruction
        if not text:
            raise ValueError("this checkpoint trained on per-episode instructions and has no fixed one: set "
                             "`instruction:` in the config, start the server with --instruction, or run the "
                             "client with --instruction")
        return text, self.tokenizer.encode([text])[0]

    def infer(self, obs: dict) -> dict:
        import torch

        if obs.get("reset"):
            self.reset()
            return {"reset": True}
        text, ids = self.instruction_for(obs)
        if self.tcp_mount is not None:
            obs = {**obs, **self._cam_to_tcp(obs)}
        batch = to_obs(obs, self.device, ids, self.n_side, body=self.vit_drop > 0)
        if self.tcp_mount is not None:   # rh20t_dataset: the mount in MuJoCo camera axes (looks along -z, y up), [1,1,4,4]
            m = (self.tcp_mount @ np.diag([1.0, -1.0, -1.0, 1.0])).astype(np.float32)
            batch["wrist_cam_T"] = torch.from_numpy(m[None, None]).to(self.device)
        if self.seed is not None:
            torch.manual_seed(self.seed + self.n_inferences)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            out = self.policy.predict_action(batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000.0
        self.n_inferences += 1
        action = out["action"][0].float().cpu().numpy().astype(np.float64)
        pred = out["action_pred"][0].float().cpu().numpy().astype(np.float64)
        if not (np.all(np.isfinite(action)) and np.all(np.isfinite(pred))):
            raise RuntimeError("policy returned non-finite actions")
        if self.tcp_mount is not None:
            action, pred = self._tcp_to_cam(action), self._tcp_to_cam(pred)
        return {"action": action, "action_pred": pred, "infer_ms": ms, **({"instruction": text} if text else {})}


    def _cam_to_tcp(self, obs: dict) -> dict:
        """The request's in-hand camera poses (eef_pos [N,3], eef_quat xyzw [N,4]) as the policy's TCP poses."""
        from scipy.spatial.transform import Rotation

        pos, quat = np.asarray(obs["eef_pos"], np.float64), np.asarray(obs["eef_quat"], np.float64)
        T = np.tile(np.eye(4), (len(pos), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = Rotation.from_quat(quat).as_matrix(), pos
        T = T @ np.linalg.inv(self.tcp_mount)
        return {"eef_pos": T[:, :3, 3], "eef_quat": Rotation.from_matrix(T[:, :3, :3]).as_quat()}

    def _tcp_to_cam(self, a: np.ndarray) -> np.ndarray:
        """Actions [N,10] (position, rot6d, gripper) of the TCP -> the same of the in-hand camera."""
        from deploy.sphere.preprocess import R_to_rot6d, action_to_T

        out = a.copy()
        for i in range(len(a)):
            T = action_to_T(a[i]) @ self.tcp_mount
            out[i, :3], out[i, 3:9] = T[:3, 3], R_to_rot6d(T[:3, :3])
        return out


# ---------------------------------------------------------------- dummy
def dummy_request(rng=None, n_side: int = N_SIDE, body: bool = False) -> dict:
    """A request that passes validation: a flat table 0.8 m below the side cameras."""
    rng = rng or np.random.default_rng(0)
    K = np.array([[112.0, 0, 112], [0, 200.0, 112], [0, 0, 1]])
    E = np.eye(4)
    E[:3, :3] = np.diag([1.0, -1.0, -1.0])     # looking straight down
    E[:3, 3] = [0.5, 0.0, 0.8]
    q_down = np.array([1.0, 0.0, 0.0, 0.0])     # x y z w: 180 deg about x
    extra = {}
    if body:        # the lower-left quarter of every side view is "robot"
        b = np.zeros((n_side, SIZE, SIZE), np.float32)
        b[:, SIZE // 2:, :SIZE // 2] = 1.0
        extra["side_body"] = b
    return {
        **extra,
        "side_rgb": rng.random((n_side, 3, SIZE, SIZE), dtype=np.float32),
        "side_depth": np.full((n_side, SIZE, SIZE), 0.8, np.float32),
        "side_K": np.stack([K] * n_side).astype(np.float32),
        "side_E": np.stack([E] * n_side).astype(np.float32),
        "side_valid": np.ones(n_side, np.float32),
        "wrist_rgb": rng.random((3, SIZE, SIZE), dtype=np.float32),
        "has_wrist": np.ones(1, np.float32),
        "eef_pos": np.array([[0.5, 0.0, 0.3], [0.5, 0.0, 0.3]], np.float32),
        "eef_quat": np.stack([q_down, q_down]).astype(np.float32),
        "gripper_cmd": np.array([-1.0, -1.0], np.float32),
    }


# ---------------------------------------------------------------- main
def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a config/policy_deploy/*.yaml")
    p.add_argument("--ckpt", default=None, help="checkpoint (default: the config's)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001,
                   help="8001, so it can run beside a pi0.5 server on 8000")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None,
                   help="seed the flow sampler per inference (reproducible plans)")
    p.add_argument("--instruction", default=None,
                   help="the default instruction (overrides the config's `instruction:` and the checkpoint's own); "
                        "a client's --instruction still overrides it per run")
    p.add_argument("--warmup-rounds", type=int, default=2)
    p.add_argument("--smoke", action="store_true",
                   help="load, run the warm-up, print timings and exit (no server)")
    return p


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = build_arg_parser().parse_args()
    import yaml

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    ckpt = args.ckpt or os.path.join(REPO, conf["checkpoint"])
    sys.path.insert(0, REPO)
    from deploy.sphere.preprocess import CAMERA_INFO, calib_hash, load_calib
    calib = CAMERA_INFO

    egonpc = os.path.join(REPO, conf.get("egonpc") or os.path.relpath(EGONPC, REPO))
    tcp_mount = None
    if conf.get("policy_tcp"):   # TCP-frame checkpoints only: the policy's TCP in fr3_hand_tcp -> the camera's pose in it
        from scipy.spatial.transform import Rotation

        T_tcp_ptcp = np.eye(4)
        T_tcp_ptcp[:3, :3] = Rotation.from_euler("z", float(conf["policy_tcp"]["yaw_deg"]), degrees=True).as_matrix()
        T_tcp_ptcp[2, 3] = float(conf["policy_tcp"]["offset_z"])
        tcp_mount = np.linalg.inv(T_tcp_ptcp) @ load_calib(calib)[conf["wrist_camera"]["calibration"]]["E"]
        logger.info("policy TCP frame: in-hand camera at %s m in it", np.round(tcp_mount[:3, 3], 3).tolist())
    policy = SphereServerPolicy(ckpt, args.device, calib_hash=calib_hash(calib), seed=args.seed,
                                egonpc=egonpc, instruction=args.instruction or conf.get("instruction"),
                                tcp_mount=tcp_mount)
    logger.info("metadata: %s", policy.metadata)
    warm = {} if policy.instruction or policy.tokenizer is None else {"instruction": "pick up the object"}

    for i in range(max(0, args.warmup_rounds)):
        out = policy.infer({**dummy_request(n_side=policy.n_side, body=policy.vit_drop > 0), **warm})
        logger.info("warm-up %d: %.0f ms, action %s", i, out["infer_ms"], out["action"].shape)
    policy.reset()
    if args.smoke:
        times = [policy.infer({**dummy_request(n_side=policy.n_side, body=policy.vit_drop > 0), **warm})["infer_ms"]
                 for _ in range(5)]
        print(f"smoke ok: {policy.n_side} side cameras, action (8, 10); infer ms {np.round(times, 1).tolist()}")
        return

    if OPENPI_SRC not in sys.path:
        sys.path.insert(0, OPENPI_SRC)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    logger.info("serving on %s:%d", args.host, args.port)
    WebsocketPolicyServer(policy, host=args.host, port=args.port,
                          metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Policy server for pi0.5 finetunes that output absolute 10-D poses.

Lets deploy/deploy_sphere.py drive such a checkpoint unchanged: this file
speaks the sphere request and response (see deploy/sphere_policy_server.py) and
converts them to and from openpi's. Run it from the repo root in openpi's venv:

    third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/<checkpoint>.yaml
    python -m deploy.deploy_sphere --config config/<checkpoint>.yaml --dry-run --max-steps 30

JAX reserves most of the GPU. To share it with another server, set
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5.

deploy/pi05_policy_server.py is a different thing: it serves stock DROID
checkpoints (joint actions) with the panel's extras.

What a checkpoint must satisfy
------------------------------
Its output transforms return absolute poses of ticks t+1, t+2, ... as
(H >= 16, 10): wrist camera position in W, rot6d rows, gripper (>0 close).
Only the shape can be checked here; the frame and gripper convention are the
config's responsibility. Everything else specific to a checkpoint is in its
config:

    openpi_config   {file, factory, args, env}: factory(**args) -> openpi TrainConfig;
                    env = environment variables the config file reads at import
    prompt          the fixed text prompt
    inputs          {model input key: robot camera name}
    image_size      [height, width] of the images the model trained on
    state_key       model input key of the 10-D state
    extra_image_slots  optional {model image slot: robot camera name}: a camera
                    the training transforms have no input for, placed in a slot
                    they leave empty and masked. The model never saw an image
                    there during this finetune, so this is an experiment.

Aligning the chunk
------------------
A sphere response starts earlier than a pi0.5 plan: action[0] is the current
tick and the client skips it, and action_pred starts at t-1. Those rows are
filled with the poses sent in the request, so the client's first executed step
is the model's first.
"""

import argparse
import dataclasses
import importlib.util
import logging
import os
import sys
import time

import numpy as np

from deploy.sphere import preprocess as pp
from deploy.sphere_policy_server import dummy_request, validate_request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_HORIZON = 16
ACTION_DIM = 10
EXTRA_IMAGES_KEY = "extra_images"

logger = logging.getLogger("pi05_finetune_server")


# ---------------------------------------------------------------- config
def used_cameras(conf: dict) -> list:
    return [*conf["inputs"].values(), *(conf.get("extra_image_slots") or {}).values()]


def check_conf(conf: dict):
    """Refuse a config whose cameras cannot work, before the slow model load."""
    for key in ("task", "openpi_config", "prompt", "inputs", "image_size", "state_key",
                "side_cameras", "wrist_camera"):
        if key not in conf:
            raise ValueError(f"config is missing {key!r}")
    known = [c["name"] for c in conf["side_cameras"]] + [conf["wrist_camera"]["name"]]
    used = used_cameras(conf)
    if not used:
        raise ValueError("config inputs is empty: the model would see nothing")
    for name in used:
        if name not in known:
            raise ValueError(f"inputs names camera {name!r}; the config has {known}")
    dropped = conf.get("drop_cameras") or []
    for name in known:
        if (name in used) == (name in dropped):
            raise ValueError(f"camera {name!r}: the model must read it (inputs, extra_image_slots) "
                             f"or it must be in drop_cameras, not both or neither "
                             f"(read {used}, drop_cameras {dropped})")
    if len(conf["image_size"]) != 2:
        raise ValueError(f"image_size is [height, width], got {conf['image_size']}")


def load_train_config(spec: dict):
    """factory(**args) from the training config file named by the config."""
    path = spec["file"] if os.path.isabs(spec["file"]) else os.path.join(REPO, spec["file"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"training config {path} not found; see third_party/README.md")
    for key, value in (spec.get("env") or {}).items():
        os.environ[key] = str(value)
    name = "_pi05_finetune_config_" + os.path.splitext(os.path.basename(path))[0]
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module      # dataclasses look their module up here
    module_spec.loader.exec_module(module)
    return getattr(module, spec["factory"])(**(spec.get("args") or {}))


class ExtraImageSlots:
    """A training config's input transform, plus images in slots it leaves empty and masked.

    The training transforms rebuild the observation and drop keys they do not
    know, so the extra images are set aside around them. Refuses to overwrite a
    slot the training transforms use.
    """

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, data: dict) -> dict:
        extra = data.pop(EXTRA_IMAGES_KEY, {})
        for transform in self.transforms:
            data = transform(data)
        for slot, image in extra.items():
            if slot not in data["image"]:
                raise ValueError(f"extra_image_slots: no slot {slot!r}; the model has {list(data['image'])}")
            if data["image_mask"][slot]:
                raise ValueError(f"extra_image_slots: {slot!r} already holds a camera in the training transforms")
            data["image"][slot] = image
            data["image_mask"][slot] = np.True_
        return data


class _DataConfigWithExtraSlots:
    """train_config.data, with its input transforms wrapped in ExtraImageSlots."""

    def __init__(self, data):
        self.data = data

    def create(self, assets_dirs, model_config):
        config = self.data.create(assets_dirs, model_config)
        group = config.data_transforms
        wrapped = dataclasses.replace(group, inputs=[ExtraImageSlots(group.inputs)])
        return dataclasses.replace(config, data_transforms=wrapped)


# ---------------------------------------------------------------- conversions
def to_image(chw: np.ndarray, size) -> np.ndarray:
    """float CHW in [0, 1] -> uint8 HWC at (height, width), resized as the training export did."""
    import cv2

    img = np.round(255.0 * np.transpose(chw, (1, 2, 0))).astype(np.uint8)
    h, w = size
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return img


def pose_row(pos, quat_xyzw, grip) -> np.ndarray:
    """One tick as a 10-D row: position, rot6d rows, gripper."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_quat(np.asarray(quat_xyzw, np.float64)).as_matrix()
    return np.concatenate([pos, pp.R_to_rot6d(R), [grip]]).astype(np.float64)


class Pi05FinetunePolicy:
    """The openpi BasePolicy surface around an openpi Policy, speaking the sphere protocol."""

    def __init__(self, policy, conf: dict, metadata: dict | None = None):
        check_conf(conf)
        self.policy = policy
        self.inputs = dict(conf["inputs"])
        self.extra_slots = dict(conf.get("extra_image_slots") or {})
        self.image_size = tuple(conf["image_size"])
        self.state_key = conf["state_key"]
        self.prompt = conf["prompt"]
        self.side_names = [c["name"] for c in conf["side_cameras"]]
        self.wrist_name = conf["wrist_camera"]["name"]
        self.n_inferences = 0
        self._metadata = {
            "policy": "sphere",         # the protocol; SpherePolicy checks for it
            "backend": "pi05_finetune",
            "task": conf["task"],
            "instruction": self.prompt,
            "n_obs_steps": 2,
            "n_action_steps": 8,
            "horizon": 16,
            "n_side": len(self.side_names),
            "extra_image_slots": self.extra_slots,
            **(metadata or {}),
        }

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def reset(self):
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()

    def _check_cameras(self, r: dict):
        """A camera is sent exactly when the model reads it; a mismatch would be silently ignored."""
        used = {*self.inputs.values(), *self.extra_slots.values()}
        sent = {n: bool(v > 0.5) for n, v in zip(self.side_names, r["side_valid"])}
        sent[self.wrist_name] = bool(r["has_wrist"][0] > 0.5)
        for name, on in sent.items():
            if on and name not in used:
                raise ValueError(f"camera {name!r} was sent but this model has no input for it; "
                                 f"mask it (drop_cameras) or give it a slot (extra_image_slots). "
                                 f"Model inputs: {self.inputs}")
            if not on and name in used:
                raise ValueError(f"camera {name!r} is masked but this model has no mask for it "
                                 f"and needs it. Model inputs: {self.inputs}")

    def to_model_input(self, r: dict) -> dict:
        images = {name: r["side_rgb"][j] for j, name in enumerate(self.side_names)}
        images[self.wrist_name] = r["wrist_rgb"]
        out = {key: to_image(images[name], self.image_size) for key, name in self.inputs.items()}
        if self.extra_slots:
            out[EXTRA_IMAGES_KEY] = {slot: to_image(images[name], self.image_size)
                                     for slot, name in self.extra_slots.items()}
        out[self.state_key] = pose_row(r["eef_pos"][-1], r["eef_quat"][-1],
                                       r["gripper_cmd"][-1]).astype(np.float32)
        out["prompt"] = self.prompt
        return out

    def infer(self, obs: dict) -> dict:
        if obs.get("reset"):
            self.reset()
            return {"reset": True}
        r = validate_request(obs, n_side=len(self.side_names))
        self._check_cameras(r)
        model_input = self.to_model_input(r)
        start = time.perf_counter()
        plan = np.asarray(self.policy.infer(model_input)["actions"], np.float64)
        ms = (time.perf_counter() - start) * 1000.0
        self.n_inferences += 1
        if plan.ndim != 2 or plan.shape[0] < MIN_HORIZON or plan.shape[1] != ACTION_DIM:
            raise RuntimeError(f"expected actions (H >= {MIN_HORIZON}, {ACTION_DIM}) of absolute "
                               f"poses, got {plan.shape}. Not an absolute-pose checkpoint?")
        if not np.all(np.isfinite(plan)):
            raise RuntimeError("policy returned non-finite actions")
        prev = pose_row(r["eef_pos"][0], r["eef_quat"][0], r["gripper_cmd"][0])
        now = pose_row(r["eef_pos"][1], r["eef_quat"][1], r["gripper_cmd"][1])
        pred = np.concatenate([prev[None], now[None], plan[:14]])       # ticks t-1, t, t+1 .. t+14
        return {"action": pred[1:9], "action_pred": pred, "infer_ms": ms}


# ---------------------------------------------------------------- loading
def warmup_request(conf: dict) -> dict:
    """A valid request with only the model's cameras switched on."""
    req = dummy_request(n_side=len(conf["side_cameras"]))
    used = set(used_cameras(conf))
    req["side_valid"] = np.array([c["name"] in used for c in conf["side_cameras"]], np.float32)
    req["has_wrist"] = np.array([conf["wrist_camera"]["name"] in used], np.float32)
    return req


def load_policy(conf: dict, ckpt: str) -> Pi05FinetunePolicy:
    check_conf(conf)
    from openpi.policies import policy_config

    if not os.path.isdir(os.path.join(ckpt, "params")):
        raise FileNotFoundError(f"{ckpt}: no params/. Copy params/ and assets/ from the training run.")
    train_config = load_train_config(conf["openpi_config"])
    if conf.get("extra_image_slots"):
        train_config = dataclasses.replace(train_config, data=_DataConfigWithExtraSlots(train_config.data))
    logger.info("loading %s from %s", train_config.name, ckpt)
    policy = policy_config.create_trained_policy(train_config, ckpt)
    calib = pp.CAMERA_INFO
    return Pi05FinetunePolicy(policy, conf, metadata={
        "target": "openpi pi0.5",
        "checkpoint": os.path.abspath(ckpt),
        "weights": "params",
        "epoch": os.path.basename(os.path.normpath(ckpt)),
        "calib_hash": pp.calib_hash(calib),
    })


# ---------------------------------------------------------------- main
def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None, help="checkpoint step directory (default: the config's)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001, help="the port deploy_sphere connects to by default")
    p.add_argument("--warmup-rounds", type=int, default=2,
                   help="dummy inferences at startup, so JAX compiles before the first real chunk")
    p.add_argument("--smoke", action="store_true",
                   help="load, run the warm-up, print timings and exit (no server)")
    return p


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    args = build_arg_parser().parse_args()
    import yaml

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    ckpt = args.ckpt or os.path.join(REPO, conf["checkpoint"])
    policy = load_policy(conf, ckpt)
    logger.info("metadata: %s", policy.metadata)

    request = warmup_request(conf)
    for i in range(max(0, args.warmup_rounds)):
        logger.info("warm-up %d: %.0f ms", i, policy.infer(request)["infer_ms"])
    if args.smoke:
        times = [policy.infer(request)["infer_ms"] for _ in range(10)]
        print(f"smoke ok: action (8, 10); infer ms {np.round(times, 1).tolist()}")
        return

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    logger.info("serving on %s:%d", args.host, args.port)
    WebsocketPolicyServer(policy, host=args.host, port=args.port,
                          metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()

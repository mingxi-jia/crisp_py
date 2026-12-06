# third_party

Upstream checkouts, cloned rather than vendored. Nothing here is modified.

| Directory | Upstream | Used for |
|---|---|---|
| `openpi/` | github.com/Physical-Intelligence/openpi | pi0.5-DROID checkpoint, policy server, `openpi_client` websocket client |
| `droid/` | github.com/droid-dataset/droid | Reference for the DROID action space and gripper convention |
| `egoNPC/` | the npc repo, branch `finetune` (9b5238a) | The sphere policies (Vla1Policy; party_host and coffee): model code, prep, checkpoints under `outputs/policy_deploy/` |
| `egoNPC_pi05/` | git worktree of `egoNPC/` at branch `pi05` (c387ee5): `git -C third_party/egoNPC worktree add --detach ../egoNPC_pi05 c387ee5` | Training configs for pi0.5 finetunes, read by `deploy/pi05_finetune_server.py` |
| `egoNPC_vitdrop/` | git worktree of `egoNPC/` at branch `pod` (0fce155): `git -C third_party/egoNPC worktree add --detach ../egoNPC_vitdrop 0fce155` | The candy attention-mask runs (`config/candy_cotrain_vitdrop_*.yaml`, need `policy.vit_drop`) |
| `egoNPC_featloss/` | git worktree of `egoNPC/` at branch `featloss` (0c1e8b3): `git -C third_party/egoNPC worktree add --detach ../egoNPC_featloss 0c1e8b3` | The candy ResNet run with the ray3d feature loss (`config/candy_cotrain_dz_resnet_fray3d.yaml`, needs `policy.feat_aux`) |
| `egoNPC_candy2ha/` | git worktree of `egoNPC/` at branch `featloss` (15f8e6d): `git -C third_party/egoNPC worktree add --detach ../egoNPC_candy2ha 15f8e6d` | The candy2ha runs (human + robot-in-human-area; `config/candy2ha_*.yaml`, task `candy3_cotrain`) |
| `egoNPC_robot21/` | git worktree of `egoNPC/` at branch `featloss` (0c8a5ad): `git -C third_party/egoNPC worktree add --detach ../egoNPC_robot21 0c8a5ad` | The robot-only candy DINO-S sphere run (`config/policy_deploy/candy_robot21_cam3_dinos.yaml`, task `candy3_cotrain`) |
| `egoNPC_camcandy/` | git worktree of `egoNPC/` at branch `cam-candy` (6cad5b9): `git -C third_party/egoNPC worktree add --detach ../egoNPC_camcandy 6cad5b9` | The robot-only candy baselines DP3 / DP3 + DINO / point map (`config/policy_deploy/candy_robot21_cam3_wristpc.yaml`, `..._wristpcfeat.yaml`, `..._wristpm.yaml`) |
| `egoNPC_da3d/` | git worktree of `egoNPC/` at branch `cam-candy` (afa987f): `git -C third_party/egoNPC worktree add --detach ../egoNPC_da3d afa987f` | The robot-only candy 3D Diffuser Actor baseline (`config/policy_deploy/candy_robot21_cam3_da3d.yaml`, `..._da3d_e290.yaml`) |
| `egoNPC_da3d_coffee/` | git worktree of `egoNPC/` at branch `cam-candy` (0686b4d): `git -C third_party/egoNPC worktree add --detach ../egoNPC_da3d_coffee 0686b4d` | The 50-demo coffee 3D Diffuser Actor baseline (its deploy config is retired: it was trained on sensor depth) |
| `egoNPC_candydroidl/` | git worktree of `egoNPC/` at branch `cam-candy` (50cd0e1): `git -C third_party/egoNPC worktree add --detach ../egoNPC_candydroidl 50cd0e1` | simple_ours L trained on candy, 5 / 10 / 21 episodes (`config/policy_deploy/candy_droidl_{pt,pt_lr2e5,scratch}_ep{5,10,21}.yaml`) and the human-area DP3 + DINO baseline (`candy2ha_wristpcfeat.yaml`) |
| `egoNPC_smolvlm/` | git worktree of `egoNPC/` at branch `cam-invariance` (d4624e6): `git -C third_party/egoNPC worktree add --detach ../egoNPC_smolvlm d4624e6` | The DROID-pretrained simple_ours SmolVLM2 checkpoint (`config/policy_deploy/droid_simple_ours_smolvlm.yaml`, `droid_simple_ours_smolvlm_tcp.yaml`, `..._av.yaml`) |
| `egoNPC_pi05coffee/` | git worktree of `egoNPC/` at branch `pod` (cb21964): `git -C third_party/egoNPC worktree add --detach ../egoNPC_pi05coffee cb21964` | The plain pi0.5 coffee checkpoint's training config (its deploy config is retired: it was trained on sensor depth) |
| `egoNPC_droidcam/` | git worktree of `egoNPC/` at branch `cam-invariance` (8675221): `git -C third_party/egoNPC worktree add --detach ../egoNPC_droidcam 8675221` | The DROID-pretrained simple_ours L / M / S checkpoints (`config/policy_deploy/droid_simple_ours_{l,m,s}.yaml`, `..._av.yaml`) |
| `egoNPC_droid/` | git worktree of `egoNPC/` at branch `pretrain` (fafc17f): `git -C third_party/egoNPC worktree add --detach ../egoNPC_droid fafc17f` | The DROID pretraining checkpoints run zero-shot (`config/droid_pretrain_*.yaml`, wrist lens `droid`) |
| `gazing_policy_b1candy/` | symlink to a git worktree of `~/patton_ws/code/gazing_policy` at `origin/b1-candy` (c001e50c; the DP3 run trained at its ancestor 22ef6335), kept on the data drive: `git -C ~/patton_ws/code/gazing_policy worktree add --detach /media/mingxi/daaata1/code/gazing_policy_b1candy c001e50c` | The B1 (DP3 + in-hand) candy baseline (`config/candy2ha_b1_dp3*.yaml`, served by `deploy/b1_policy_server.py`); also the UMI in-hand baseline (`config/policy_deploy/umi_candy_robot21*.yaml`) |
| `egoNPC_candy_dz/` | git worktree of `egoNPC/` at branch `pod` (bc992be): `git -C third_party/egoNPC worktree add --detach ../egoNPC_candy_dz bc992be` | The candy policies trained after 11-21: offset human labels (`config/candy_human_dz_*.yaml`) and the ResNet absolute-representation runs (`config/candy_cotrain_resnet_*.yaml`, which need `abs_state` / `action_frame: world`) |
| `egoNPC_candy/` | git worktree of `egoNPC/` at branch `pod` (d721c6a): `git -C third_party/egoNPC worktree add --detach ../egoNPC_candy d721c6a` | The candy sort policies (`config/*candy_*.yaml`); their checkpoints are in `/media/mingxi/daaata1/sphere_ckpts` |
| `egoNPC_pod2/` | git worktree of `egoNPC/` at branch `pod` (0f7c131): `git -C third_party/egoNPC worktree add --detach ../egoNPC_pod2 0f7c131` | The pod robot-only and co-trained policies (`config/pod_{robot,cotrain}_*.yaml`, `config/p5s_pod_*.yaml`, `config/pi05_pod_*.yaml`) |
| `egoNPC_pod/` | git worktree of `egoNPC/` at branch `pod` (5f5f1d7): `git -C third_party/egoNPC worktree add --detach ../egoNPC_pod 5f5f1d7` | The pod insertion sphere policies (`config/pod_n38_*.yaml`): model code and the prep that `deploy/sphere/ffs_depth.py` mirrors |

## Why droid/ is here

It is not imported at runtime. It is the authoritative source for two things
`deploy/deploy_pi05.py` must get right, both cited in `control/pi05_droid.py`:

- `droid/robot_ik/robot_ik_solver.py` - `max_joint_delta = 0.2`, so a
  normalised joint velocity of 1.0 means 0.2 rad per tick at 15 Hz.
- `droid/franka/robot.py:123` - `width = max_width * (1 - command)`, i.e. the
  gripper is 0 = open, 1 = closed. That is the opposite of crisp_py.

## Installing the client on the robot machine

Only `openpi_client` is needed here (few dependencies):

    pip install --no-deps -e third_party/openpi/packages/openpi-client
    pip install websockets msgpack pillow

`dm-tree` is listed as a dependency but is only imported by
`action_chunk_broker.py` and a test, neither of which this repo uses.

## Running the policy server

On a GPU machine (~4090). The `cd` matters - `scripts/serve_policy.py` is
openpi's, not this repo's, and running it from the crisp_py_new root fails
with "Failed to spawn: scripts/serve_policy.py".

    cd third_party/openpi
    GIT_LFS_SKIP_SMUDGE=1 uv sync          # first time only, installs jax etc.
    uv run scripts/serve_policy.py policy:checkpoint \
        --policy.config=pi05_droid \
        --policy.dir=gs://openpi-assets/checkpoints/pi05_droid

The `aloha` and `libero` submodules openpi's README mentions are not path
dependencies and are not needed for DROID inference.

## egoNPC (the sphere policy)

The coffee checkpoint needs `finetune`: `single-task` cannot build it. The party_host checkpoint also runs on `finetune`.
Its SigLIP text tower is not stored in the checkpoint. Install `sentencepiece` in ros_env (with the numpy pin), and
download `google/siglip-base-patch16-224` to the Hugging Face cache once; the server then loads it offline.

Imported at runtime by `deploy/sphere_policy_server.py` (the model) and by
`deploy/sphere/test_preprocess.py` (to check our preprocessing against
`npc/scripts/data_prep/party_host/party_host_prep.py` bit for bit). The robot
side (`deploy/deploy_sphere.py`, `deploy/sphere/`) does not import it.

The server runs in `ros_env`, which has torch, pytorch3d, timm, hydra and dill.
It also needs healpy, pinned to keep ros_env's numpy 1.26.4 (healpy 1.20 pulls
in numpy 2):

    pip install "healpy<1.20" "astropy<7"

At deploy time it uses `config/camera_info.yaml`, the rig's one calibration file,
like every other policy. `npc/scripts/data_prep/party_host/camera_info_cam1fit.yaml`
is the calibration the party_host training data was prepped with; only
`deploy/sphere/test_preprocess.py` still reads it, to compare our preprocessing
with the prep code's. Its cam1 pose (an 11-01 ICP refit) is 11.7 mm / 1.82 deg
from the current one; the old pose is kept in a comment in config/camera_info.yaml.

python -m deploy.rollout_review --root rollouts


# policy server
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_scratch.yaml   # from scratch: SigLIP only, last 2 blocks tuned
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_setfrz.yaml    # RH20T + frozen ray attention
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_setfrz_ih.yaml

# deploy (pod_n38_scratch or pod_n38_setfrz)
python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_scratch.yaml --home --rate 7.5 --max-steps 9999 --title pod_scratch 
python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_setfrz.yaml --home --rate 7.5 --max-steps 9999 --title pod_setfrz
python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_setfrz.yaml --home --max-steps 9999 --title pod_setfrz
python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_setfrz_ih.yaml --home --rate 7.5 --max-steps 9999 --title pod_setfrz_ih

## camera-drop tests (side-camera dropout was trained for pod)
python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_setfrz.yaml --home --rate 7.5 --drop-cameras cam2

## checks
# step through chunks: page at http://localhost:7014 shows obs + sphere, Proceed / Space executes each chunk
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_setfrz.yaml --home --max-steps 9999 --obs-preview
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_setfrz.yaml --smoke
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deploy/sphere/test_ffs_depth.py -q


# pod insertion, robot-only and co-trained sphere checkpoints (11-19); in-hand camera fed
# configs: pod_cotrain_setfrz, pod_robot_setfrz, pod_cotrain_scratch, pod_robot_scratch
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_cotrain_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pod_cotrain_setfrz.yaml --home --rate 7.5 --max-steps 9999 --title pod_insertion_cotrain_setfrz_robot_area --wait-reach --reach-tol-mm 5


## from scratch (SigLIP only, last 2 blocks tuned), co-trained / robot-only
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_cotrain_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pod_cotrain_scratch.yaml --rate 7.5 --max-steps 9999 --title pod_cotrain_scratch --reach-tol-mm 5 
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_robot_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_scratch.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_scratch.yaml --home --rate 5.5 --max-steps 9999 --title pod_robot_scratch_human_area --wait-reach step --reach-tol-mm 5 
## RH20T + frozen ray attention, robot-only
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_robot_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_setfrz.yaml --home --max-steps 9999 --title pod_robot_setfrz_human_area --wait-reach --reach-tol-mm 5 

# pod insertion, plain pi0.5 (cam1 + agentview + in-hand), co-trained / robot-only
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_pod_cotrain.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_pod_cotrain.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_pod_cotrain.yaml --home --max-steps 9999 --title pi05_pod_cotrain
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_pod_robot.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_pod_robot.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_pod_robot.yaml --home --rate 5.5 --max-steps 9999 --title pi05_pod_robot_human_area --wait-reach --reach-tol-mm 5 

# pod insertion, pi0.5 + sphere (p5s), co-trained / robot-only; in-hand camera fed
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_pod_cotrain.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_pod_cotrain.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_pod_cotrain.yaml --home --max-steps 9999 --title p5s_pod_cotrain
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_pod_robot.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_pod_robot.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_pod_robot.yaml --home --rate 5.5 --max-steps 9999 --title p5s_pod_robot_robot_human_area --wait-reach --reach-tol-mm 5 

# pod insertion, robot-only 2D-token control (vla_space image, RH20T image init); in-hand camera fed
python -m deploy.sphere_policy_server --config config/policy_deploy/pod_robot_img.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_img.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_img.yaml --home --max-steps 9999 --title pod_robot_img


python -m deploy.deploy_sphere --config config/policy_deploy/pod_robot_img.yaml --home --rate 5.5 --max-steps 9999 --title pod_robot_img_human_area --wait-reach step --reach-tol-mm 5 

# ===================== candy sort (11-21); checkpoints in /media/mingxi/daaata1/sphere_ckpts =====================
# robot server
./scripts/start_all.sh --config candy_sort_deploy   # = --controller policy --task candy_sort --home --ff-force-z -2
./scripts/start_all.sh --controller policy --task candy_sort --home
# first check on a new setup
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_setfrz.yaml --check-geometry

## sphere RH20T, frozen ray attention, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_setfrz.yaml --home --max-steps 9999 --title candy_cotrain_setfrz_human_area --rate 5.5 --wait-reach step --reach-tol-mm 5 

## sphere from scratch, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_scratch.yaml --home --max-steps 9999 --title candy_cotrain_scratch_human_area --rate 5.5 --reach-tol-mm 5 

## 2D tokens from RH20T, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_img.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_img.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_img.yaml --home --max-steps 9999 --title candy_cotrain_img

## 2D tokens from scratch, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_img_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_img_scratch.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_img_scratch.yaml --home --max-steps 9999 --title candy_cotrain_img_scratch

## pi0.5 + sphere from RH20T, frozen ray attention, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_cotrain_rh20t.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_cotrain_rh20t.yaml --home --max-steps 9999 --title p5s_candy_cotrain_rh20t_human_area --rate 5.5 --reach-tol-mm 5 

## pi0.5 + sphere from pi0.5 base, co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_cotrain_base.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_cotrain_base.yaml --home --max-steps 9999 --title p5s_candy_cotrain_base_human_area --rate 5.5 --reach-tol-mm 5 

## plain pi0.5, co-trained
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_candy_cotrain.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_candy_cotrain.yaml --home --max-steps 9999 --title pi05_candy_cotrain_human_area --rate 5.5 --reach-tol-mm 5 

## sphere RH20T, frozen ray attention, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_setfrz.yaml --home --max-steps 9999 --title candy_human_setfrz_human_area --rate 5.5 --reach-tol-mm 5 --mask-robot

## sphere from scratch, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_scratch.yaml --home --max-steps 9999 --title candy_human_scratch_human_area --rate 5.5 --reach-tol-mm 5 

## 2D tokens from RH20T, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_img.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img.yaml --home --max-steps 9999 --title candy_human_img

## 2D tokens from scratch, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_img_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img_scratch.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img_scratch.yaml --home --max-steps 9999 --title candy_human_img_scratch

## pi0.5 + sphere from RH20T, frozen ray attention, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_human_rh20t.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_rh20t.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_rh20t.yaml --home --max-steps 9999 --title p5s_candy_human_rh20t

## pi0.5 + sphere from pi0.5 base, human-only
python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_human_base.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_base.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_base.yaml --home --max-steps 9999 --title p5s_candy_human_base

## plain pi0.5, human-only
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_candy_human.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_candy_human.yaml --home --max-steps 9999 --title pi05_candy_human_human_area --rate 5.5 --reach-tol-mm 5 

# candy sort, human-only models WITH the in-hand camera (not trained that way: an experiment)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_setfrz_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_setfrz_ih.yaml --home --max-steps 9999 --title candy_human_setfrz_ih_human_area --rate 5.5 --reach-tol-mm 5 --mask-robot

python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_scratch_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_scratch_ih.yaml --home --max-steps 9999 --title candy_human_scratch_ih_human_area --rate 5.5 --reach-tol-mm 5 --mask-robot

python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_img_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img_ih.yaml --home --max-steps 9999 --title candy_human_img_ih

python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_img_scratch_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_img_scratch_ih.yaml --home --max-steps 9999 --title candy_human_img_scratch_ih

python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_human_rh20t_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_rh20t_ih.yaml --home --max-steps 9999 --title p5s_candy_human_rh20t_ih

python -m deploy.sphere_policy_server --config config/policy_deploy/p5s_candy_human_base_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/p5s_candy_human_base_ih.yaml --home --max-steps 9999 --title p5s_candy_human_base_ih

XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_candy_human_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/pi05_candy_human_ih.yaml --home --max-steps 9999 --title pi05_candy_human_ih

# candy sort, co-trained sphere models TRAINED WITH THE ROBOT MASK (arm removed from the side depth, 4 cm, fingers kept)
# The mask is in the config (robot_mask block): do NOT add --mask-robot. --no-mask-robot turns it off for a comparison.
## look at what the mask removes first (no policy server, no motion): writes robot_mask_<cam>.png
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_rmask_setfrz.yaml --check-geometry

## sphere from RH20T, ray attention frozen, robot mask
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_rmask_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_rmask_setfrz.yaml --home --max-steps 9999 --title candy_cotrain_rmask_setfrz_human_area --rate 5.5 --reach-tol-mm 5

## sphere from scratch, robot mask
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_rmask_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_rmask_scratch.yaml --home --max-steps 9999 --title candy_cotrain_rmask_scratch_human_area --rate 5.5 --reach-tol-mm 5

# candy sort, human-only sphere RH20T with the OFFSET human labels (dz: labels lowered 4.9 cm; recommended over candy_human_setfrz)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_dz_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_dz_setfrz.yaml --home --max-steps 9999 --title candy_human_dz_setfrz_human_area --rate 5.5 --reach-tol-mm 5
## same checkpoint with the in-hand camera on (not trained that way)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_dz_setfrz_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_dz_setfrz_ih.yaml --home --max-steps 9999 --title candy_human_dz_setfrz_ih_human_area --rate 5.5 --reach-tol-mm 5 --wait-reach step 
## old human labels: config/policy_deploy/candy_human_setfrz.yaml / candy_human_setfrz_ih.yaml above (same checkpoint as before)

# candy sort, co-trained sphere with a ResNet-18 encoder, absolute representations (old human labels)
## fully absolute: absolute state + absolute actions
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_resnet_abs.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_resnet_abs.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_resnet_abs.yaml --home --max-steps 9999 --title candy_cotrain_resnet_abs_human_area --rate 5.5 --reach-tol-mm 5
## pi0.5 style: absolute state + relative actions
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_resnet_pi05rep.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_resnet_pi05rep.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_resnet_pi05rep.yaml --home --max-steps 9999 --title candy_cotrain_resnet_pi05rep

# candy sort, co-trained sphere ResNet-18 + ray3d feature loss (offset human labels; in-hand fed)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_dz_resnet_fray3d.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_dz_resnet_fray3d.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_dz_resnet_fray3d.yaml --home --max-steps 9999 --title candy_cotrain_dz_resnet_fray3d

# candy sort, co-trained sphere ResNet-18 + ray3d feature loss, BOTH EMBODIMENTS MASKED (offset human labels; in-hand fed)
# The robot mask is in the config: do NOT add --mask-robot.
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_bmask_dz_resnet_fray3d.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_bmask_dz_resnet_fray3d.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_bmask_dz_resnet_fray3d.yaml --home --max-steps 9999 --title candy_cotrain_bmask_dz_resnet_fray3d

# candy sort, co-trained sphere with the ATTENTION MASK (vit_drop: robot patches dropped inside SigLIP) + both embodiments masked in the depth
# Offset human labels, in-hand fed. The masks are in the config: do NOT add --mask-robot.
## sphere from RH20T, ray attention frozen
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_vitdrop_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_vitdrop_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_vitdrop_setfrz.yaml --home --max-steps 9999 --title candy_cotrain_vitdrop_setfrz
## sphere from scratch
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_vitdrop_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_vitdrop_scratch.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_vitdrop_scratch.yaml --home --max-steps 9999 --title candy_cotrain_vitdrop_scratch

# candy sort, sphere from the DROID init, ray attention frozen, offset human labels (dz); in-hand fed. No depth mask: do NOT add --mask-robot.
## co-trained
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_dz_droid_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_dz_droid_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_dz_droid_setfrz.yaml --home --max-steps 9999 --title candy_cotrain_dz_droid_setfrz
## human-only, in-hand fed (not the trained condition; candy_human_dz_droid_setfrz.yaml masks it as trained)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_human_dz_droid_setfrz_ih.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_dz_droid_setfrz_ih.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_human_dz_droid_setfrz_ih.yaml --home --max-steps 9999 --title candy_human_dz_droid_setfrz_ih

# candy sort "candy2ha": human demos + the 5 robot episodes recorded in the human area; sphere from the DROID init, ray attention frozen
## raw (in-hand fed; no depth mask: do NOT add --mask-robot)
python -m deploy.sphere_policy_server --config config/policy_deploy/candy2ha_droid_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_droid_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_droid_setfrz.yaml --home --max-steps 9999 --title candy2ha_droid_setfrz
## both embodiments depth-masked, NO in-hand camera (never read in training). The robot mask is in the config: do NOT add --mask-robot.
python -m deploy.sphere_policy_server --config config/policy_deploy/candy2ha_bmask_noih_droid_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_bmask_noih_droid_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_bmask_noih_droid_setfrz.yaml --home --max-steps 9999 --title candy2ha_bmask_noih_droid_setfrz

# candy sort, 5 / 10 / 21-episode comparison (robot only, original area, front camera (agentview) + in-hand, ~12.3k steps each)
# Same three commands for every config below; swap the config name (and --title).
#   simple_ours L, DROID-pretrained, lr 1e-4:  candy_droidl_pt_ep5        candy_droidl_pt_ep10        candy_droidl_pt_ep21
#   simple_ours L, DROID-pretrained, lr 2e-5:  candy_droidl_pt_lr2e5_ep5  candy_droidl_pt_lr2e5_ep10  candy_droidl_pt_lr2e5_ep21
#   simple_ours L, no pretraining:             candy_droidl_scratch_ep5   candy_droidl_scratch_ep10   candy_droidl_scratch_ep21
#   raw DINO-S sphere:                         candy_robot5_cam3_dinos    candy_robot10_cam3_dinos    candy_robot21_cam3_dinos
# The L models are 889M parameters (7 GB checkpoints, ~60 ms per chunk); instruction "sort the candies" is in the checkpoint.
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_droidl_pt_ep21.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_droidl_pt_ep21.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_droidl_pt_ep21.yaml --home --max-steps 9999 --title candy_droidl_pt_ep21
```

# candy sort, HUMAN AREA, all three side cameras + in-hand
## DP3 + DINO baseline co-trained on 5 robot (human area) + 20 human demos (the DP3 counterpart of candy2ha_droid_setfrz)
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy2ha_wristpcfeat.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_wristpcfeat.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_wristpcfeat.yaml --home --max-steps 9999 --title candy2ha_wristpcfeat

# co-train 5 robot (human area) + 20 human, unpretrained L (candy2ha_droidl_scratch_e110_s0, epoch 110), 3 side cameras + in-hand
python -m deploy.sphere_policy_server --config config/policy_deploy/candy2ha_droidl_scratch.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_droidl_scratch.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_droidl_scratch.yaml --home --max-steps 9999 --title candy2ha_droidl_scratch
```
## sphere from the DROID init on the 5 robot (human area) episodes only (the robot-only reference of candy2ha_droid_setfrz)
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candyha_robot5_droid_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candyha_robot5_droid_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candyha_robot5_droid_setfrz.yaml --home --max-steps 9999 --title candyha_robot5_droid_setfrz
```

# DROID PRETRAINING checkpoints, zero-shot on this rig (two side cameras cam1 + cam2, 10 Hz, in-hand fed, wrist cropped to DROID's lens)
# Task text: `instruction:` in the config is the server's default; --instruction "..." on the CLIENT sets it for one run (no server restart).
# --instruction works with every language checkpoint (candy fine-tunes too: it then replaces their fixed "sort the candies").
## sphere tokens
python -m deploy.sphere_policy_server --config config/policy_deploy/droid_pretrain_sphere.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/droid_pretrain_sphere.yaml --dry-run --max-steps 30 --instruction "put the candy in the bowl"
python -m deploy.deploy_sphere --config config/policy_deploy/droid_pretrain_sphere.yaml --home --max-steps 9999 --title droid_pretrain_sphere --instruction "put the candy in the bowl"
## 2D image tokens
python -m deploy.sphere_policy_server --config config/policy_deploy/droid_pretrain_img.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/droid_pretrain_img.yaml --dry-run --max-steps 30 --instruction "put the candy in the bowl"
python -m deploy.deploy_sphere --config config/policy_deploy/droid_pretrain_img.yaml --home --max-steps 9999 --title droid_pretrain_img --instruction "put the candy in the bowl"
## agentview + in-hand only (cam1 fills the second side slot and is masked): the same commands with
## config/policy_deploy/droid_pretrain_sphere_av.yaml / config/policy_deploy/droid_pretrain_img_av.yaml

# candy sort "candy2ha", B1 BASELINE: DP3-style point cloud + in-hand image diffusion policy (in-hand fed). OTHER SERVER MODULE, same client.
# No depth mask: do NOT add --mask-robot. No language: --instruction is refused.
## as trained: DDPM 100 steps, ~0.57 s per chunk (the arm waits that long between chunks)
python -m deploy.b1_policy_server --config config/policy_deploy/candy2ha_b1_dp3.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_b1_dp3.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_b1_dp3.yaml --home --max-steps 9999 --title candy2ha_b1_dp3
## fast sampler: DDIM 10 steps, ~0.17 s per chunk (same weights)
python -m deploy.b1_policy_server --config config/policy_deploy/candy2ha_b1_dp3_ddim.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_b1_dp3_ddim.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy2ha_b1_dp3_ddim.yaml --home --max-steps 9999 --title candy2ha_b1_dp3_ddim

## candy3 (21 robot + 5 robot in human area + 20 human), ResNet-18 sphere, epoch 44 — in-hand fed
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy3_resnet.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy3_resnet.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy3_resnet.yaml --home --max-steps 9999 --title candy3_resnet
```

## candy3 (21 robot + 5 robot in human area + 20 human), DROID-init sphere, epoch 44 — in-hand fed
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy3_droid_setfrz.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy3_droid_setfrz.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy3_droid_setfrz.yaml --home --max-steps 9999 --title candy3_droid_setfrz
```

## candy robot-only (21 original-area episodes), DINO-S sphere, front camera (agentview) + in-hand, epoch 73
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_dinos.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_dinos.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_dinos.yaml --home --max-steps 9999 --title candy_robot21_cam3_dinos
```

## candy robot-only (21 original-area episodes), DP3 baseline (in-hand RGB + front-camera depth point cloud), epoch 73
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_wristpc.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpc.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpc.yaml --home --max-steps 9999 --title candy_robot21_cam3_wristpc
```

## candy robot-only (21 original-area episodes), DP3 + DINO baseline (as DP3, points also carry front-camera DINO features), epoch 73
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_wristpcfeat.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpcfeat.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpcfeat.yaml --home --max-steps 9999 --title candy_robot21_cam3_wristpcfeat
```

## candy robot-only (21 original-area episodes), point-map baseline (in-hand RGB + front-camera depth as an in-hand point map), epoch 73
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_wristpm.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpm.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_wristpm.yaml --home --max-steps 9999 --title candy_robot21_cam3_wristpm
```

## candy robot-only (21 original-area episodes), 3D Diffuser Actor (3DDA) baseline, front camera RGB-D + in-hand RGB, epoch 73 (~0.17 s per chunk)
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_da3d.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_da3d.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_da3d.yaml --home --max-steps 9999 --title candy_robot21_cam3_da3d
```

## candy robot-only (21 original-area episodes), 3DDA baseline continued to epoch 290 (~48k steps; use this one, not the epoch-73 run above)
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/candy_robot21_cam3_da3d_e290.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_da3d_e290.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/candy_robot21_cam3_da3d_e290.yaml --home --max-steps 9999 --title candy_robot21_cam3_da3d_e290
```

## DROID pretraining, simple_ours L (ray grid, pi0.5 SigLIP), zero-shot: cam1 + cam2 + in-hand, 10 Hz
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/droid_simple_ours_l.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_l.yaml --dry-run --max-steps 30 --instruction "put the candy in the bowl"
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_l.yaml --home --max-steps 9999 --title droid_simple_ours_l --instruction "put the candy in the bowl"
```

## DROID pretraining, simple_ours L, zero-shot: agentview + in-hand only
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/droid_simple_ours_l_av.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_l_av.yaml --dry-run --max-steps 30 --instruction "put the candy in the bowl"
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_l_av.yaml --home --max-steps 9999 --title droid_simple_ours_l_av --instruction "put the candy in the bowl"
```

## DROID pretraining, simple_ours M and S (smaller, DINOv3 ViT-S), zero-shot: the simple_ours L commands above with
## config/policy_deploy/droid_simple_ours_m.yaml / droid_simple_ours_s.yaml (cam1 + cam2 + in-hand), or
## droid_simple_ours_m_av.yaml / droid_simple_ours_s_av.yaml (agentview + in-hand only)

## candy robot-only (21 original-area episodes), UMI baseline, in-hand RGB only, epoch 70 — different server module
```bash
python -m deploy.b1_policy_server --config config/policy_deploy/umi_candy_robot21.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/umi_candy_robot21.yaml --dry-run --max-steps 30
python -m deploy.deploy_sphere --config config/policy_deploy/umi_candy_robot21.yaml --home --max-steps 9999 --title umi_candy_robot21
# fast sampler (DDIM 10 steps, ~0.05 s per chunk instead of ~0.45 s): same commands with umi_candy_robot21_ddim.yaml
```

## DROID simple_ours SmolVLM2 (610M), zero-shot. Checkpoint downloaded mid-training (step ~148k); re-download latest.ckpt after it finishes (see the config header).
```bash
python -m deploy.sphere_policy_server --config config/policy_deploy/droid_simple_ours_smolvlm_av.yaml
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_smolvlm_av.yaml --dry-run --max-steps 30 --instruction "put the candy in the bowl"
python -m deploy.deploy_sphere --config config/policy_deploy/droid_simple_ours_smolvlm_av.yaml --home --max-steps 9999 --title droid_simple_ours_smolvlm_av --instruction "put the candy in the bowl"
```
(`droid_simple_ours_smolvlm.yaml` = cam1 + cam2 + in-hand, DROID's two-side-camera layout.)

## DROID simple_ours SmolVLM2, TCP-frame variant (mount input), zero-shot. Downloaded mid-training (step ~109k); same commands with
## droid_simple_ours_smolvlm_tcp_av.yaml (front + in-hand) or droid_simple_ours_smolvlm_tcp.yaml (cam1 + cam2 + in-hand).

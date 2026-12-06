# starting command (presets live in config/launch/*.json; extra flags override them)
./scripts/start_all.sh --config pod_insertion_teleop
./scripts/start_all.sh --config pod_insertion_deploy
./scripts/start_all.sh --config candy_sort_deploy

# the same, spelled out:
./scripts/start_all.sh --controller teleop --task pod_insertion --home --ff-force-z -2 --integral
./scripts/start_all.sh --controller policy --task pod_insertion --home --ff-force-z -2 --integral
./scripts/start_all.sh --stop

# Commands basics
python -m control.control_basics --print_current_pose
python -m control.control_basics --goto 0.45 0.0 0.25 --speed 0.1 --yes # default home pose
python -m control.control_basics --goto 0.45 0.07 0.25 --speed 0.1 --yes # pod_insertion home pose
python -m control.control_basics --goto 0.45 0.00 0.25 --speed 0.1 --yes # candy sort home pose

python -m control.control_basics --home

# Teleop
python -m deploy.deploy_spacemouse --action-size 0.01 --no-brake

# Debug controller command
python -m deploy.debug_teleop_log --live-vis --no-brake
python -m deploy.debug_teleop_plot --show


# New Home Pose capturing
python -m control.home_pose --task pod_insertion
python -m control.home_pose --list-tasks

# live update controller commands
export ROS_DOMAIN_ID=100
export ROS_NETWORK_INTERFACE=enp4s0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=$PWD/config/cyclone_config.xml

ros2 param get /cartesian_impedance_controller task.k_pos_x

ros2 param set /cartesian_impedance_controller task.k_pos_x 850.0
ros2 param set /cartesian_impedance_controller task.k_pos_y 550.0
ros2 param set /cartesian_impedance_controller task.k_pos_z 500.0


./scripts/tune.sh
./scripts/tune.sh --show 
./scripts/tune.sh --reset


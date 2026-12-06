# camera tuning
python -m record.tune_cameras
python scripts/live_ffs_pcd.py --2d --scale 1.0 

python -m record.tune_cameras

# drive
python -m record.pedal_record --out /media/mingxi/daaata1/realworld_experiment/test
python -m record.inspect_data /media/mingxi/daaata1/realworld_experiment/test

# local
## Human
python -m record.pedal_record --out /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test
python -m record.inspect_data /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test

## Robot Teleop
python -m record.robot_recorder --out /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test_robot  --action-size 0.01 --no-brake --home
python -m record.inspect_data /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test_robot

## Robot kinesthetic (Franka Pilot buttons: circle = start/stop, down = gripper, up = home)
./scripts/start_all.sh --config candy_sort_fci_programming
python -m record.pilot_record --out /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test_pilot
python -m record.inspect_data /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/test_pilot

# Draft Section
python -m record.pedal_record --out /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/candy_sort_human
python -m record.inspect_data /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/candy_sort_human

python -m record.robot_recorder --out /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/candy_sort_robot_human_area  --action-size 0.01 --no-brake --home
python -m record.inspect_data /home/mingxi/mingxi_ws/crisp/crisp_py_new/episodes/candy_sort_robot_human_area

# Compress
cd episodes
tar -czf candy_sort_robot_human_area.tar.gz candy_sort_robot_human_area
scp candy_sort_robot_human_area.tar.gz jyin47@ssh.ccv.brown.edu:/oscar/data/stellex/jyin47/XEMB/realworld_exp/candy_sort/.

cd episodes
tar -czf peg_insertion_robot.tar.gz peg_insertion_robot
scp peg_insertion_robot.tar.gz jyin47@ssh.ccv.brown.edu:/oscar/data/stellex/jyin47/XEMB/realworld_exp/peg_insertion/.
@echo off
cd /d "%~dp0..\.."
set "OUT=runs\finger_calibration_20261205-182650\angle_rule_live_manual_%RANDOM%"
"D:\Conda\envs\gesture-mouse\python.exe" experiments/mouse_data/demo_angle_rules.py --mouse --output "%OUT%"
pause

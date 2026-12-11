# Radar–camera fusion for forward collision warning

## Run on Windows
Extract the ZIP. Open PowerShell in the folder containing live.py. Use the same Python 3.10 environment that successfully ran CARLA manual_control.py. The examples use the Windows Python launcher. If you used a virtual environment, activate it and substitute python for py -3.10.

1. Run the offline checks: `py -3.10 check.py`.
2. Verify your installed simulator client: `py -3.10 -c "import carla; print(carla.__file__)"`. Use the client matching your server build.
3. Install the vision packages: `py -3.10 -m pip install "numpy<2" "opencv-python<4.12" "ultralytics>=8.2,<9"`.
4. Start your usual CarlaUE4.exe on port 2000 in a dedicated session. Close manual_control.py and other clients that tick the world. Start with an empty Town10HD_Opt. A blocked spawn point requires a clear road or a fresh server.
5. Run `py -3.10 live.py`. The first run downloads pretrained YOLOv8n weights. For offline use, place yolov8n.pt beside the script first. Allow CPU inference to finish.
6. Open the numbered JPEGs and frames.csv in the newest runs folder. Watch the radar dots and YOLO box as the ego approaches. Record estimate coverage and the mean absolute error together. A missing estimate counts against coverage.

## Understand and demonstrate
The ego follows a scripted straight approach of roughly 1 m per 0.1 s tick toward a parked lead vehicle. The script adds a parked distractor if a suitable right-hand lane exists. Motion is kinematic. The detector uses RGB pixels. Radar returns supply forward distance and lateral position. Both sensors share a pose and frame number. Projection maps CARLA forward/right/up coordinates into image pixels. Discard ambiguous returns and require three hits per box. Select a target inside a fixed straight-ahead corridor and use its recent change in distance to estimate closing speed. The warning threshold is 3 s. Actor bounding boxes enter scoring only. Radar surface measurements and the simulator bounding-box rear face can differ.

Review three frames: the first detection, the first warning and the closest approach. Explain one missed or noisy estimate. Inspect labels in the images before quoting results. The built-in checks exercise idealized inputs. The live run measures one scripted encounter. A CV metric should include its scenario, denominator and unit. Lane curvature, overlapping boxes, target switches and sparse radar returns are limitations. This prototype issues visual warnings only.

## Change one variable yourself
Repeat the same encounter with minimum radar hits per box set to 1, 3 and 5 in fusion.py. Keep the detector, map and route fixed. Record frame coverage and conditional range error for each configuration. Since radar sampling can vary, repeat each configuration several times. Explain which setting you chose and why.

Reference: https://carla.readthedocs.io/en/latest/ref_sensors/

# ChArUco calibration for piper_restaurant_manipulation

The current printed board is `charuco_9x7_25mm_A4.pdf`. It uses 9 columns by
7 rows, 25 mm squares, 18.75 mm markers, `DICT_4X4_50` and the non-legacy
OpenCV pattern. The board measures 225 × 175 mm and has 48 inner corners.
Print the **landscape A4** PDF at 100% / actual size without scaling. Measure
its 100 mm scale line and several 25 mm squares before use. Keep the print flat.
The 7 × 10 board files are retained for the previous calibration and are not
compatible with the current tools.

`config/charuco_calibration.yaml` defines the image size (640 × 480), minimum
16 corners, 24 recommended corners, 40 intrinsic samples, 40 hand-eye poses,
0.30–0.60 m board-centre distance, 1 s capture interval and settling time,
blur rejection, and the PARK eye-in-hand method. The 100.0 Laplacian variance
threshold is a starting value and may need adjustment for lighting and focus.
The working distance is 0.40 m. Use a variety of positions and tilts, and keep
the camera and board stationary during each capture.

From this package's source directory, after sourcing the ROS environment, run:

```bash
python3 tools/generate_charuco_board.py
calibration_output="$(mktemp -d)"
python3 tools/intrinsic_calibrate.py --output "$calibration_output/piper_restaurant_manipulation_intrinsics.yaml"
python3 tools/screen_handeye_calibrate.py --output "$calibration_output/piper_restaurant_manipulation_handeye.yaml"
```

The intrinsic tool requests manual board movements and checks for nearly
identical views. Since intrinsics are initially unknown, measure the working
distance yourself. It writes a ROS camera calibration YAML and reports the RMS
reprojection error against the 0.5-pixel target. It does not automatically
install the intrinsics into the RealSense driver. Hand-eye calibration reads
`CameraInfo` from the running driver and requires valid intrinsics for the
640 × 480 stream; configure the camera's actual intrinsics before capturing.

The hand-eye tool defaults to manual arm positioning and does not move the
arm. Keep the board fixed in the base frame and use distinct, varied arm
orientations for all 40 samples. It looks up the arm transform at the image
acquisition time and rejects board distances outside 0.30–0.60 m. To use MoveIt
motion instead, supply `--poses-file poses.yaml` containing a `poses`
list of at least 40 six-element joint-angle lists in radians. Each pose is
planned before execution. Check robot state and collision geometry before use.
Run either tool with `--help` to override the image topics, frames or config.

Hand-eye output is written as a new file with `configured: false`. Review the
sample quality and independently validate the transform before replacing this
package's `config/camera_extrinsics.yaml` and enabling it. Current extrinsics
remain the measured results from the former 7 × 10 board and are not new PARK
measurements. The retained `screen_handeye_calibrate_legacy_7x10.py` targets
the old board only and must not be used with the new print. ROS package builds
install the tools under `share/piper_restaurant_manipulation/tools`, so their configuration can also
be found relative to that installed directory.

The calibration tools need OpenCV with `cv2.aruco.CharucoDetector` (OpenCV
4.7 or newer with ArUco support), NumPy, PyYAML and ReportLab. ROS capture
also requires `rclpy`, `cv_bridge`, TF and the camera message packages.

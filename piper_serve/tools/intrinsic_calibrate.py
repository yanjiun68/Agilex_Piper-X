#!/usr/bin/env python3
"""Run configured ChArUco camera intrinsic calibration."""
from charuco_intrinsic_calibrate import main

if __name__ == '__main__':
    main(default_image_topic='/camera/camera/color/image_raw',
         default_camera_info_topic='/camera/camera/color/camera_info')

#!/usr/bin/env python3
"""Run the configured printed-board eye-in-hand calibration."""
from charuco_handeye_calibrate import main

if __name__ == '__main__':
    main(default_image_topic='/camera/camera/color/image_raw',
         default_camera_info_topic='/camera/camera/color/camera_info',
         default_base_frame='base_link', default_camera_link_frame='camera_link')

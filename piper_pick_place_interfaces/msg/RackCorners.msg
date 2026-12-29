# Four 3D projections of detected rack corners. The detector defaults to the
# visible blue upper rim; it can also use 2D bounding-box corners.
# All points share the image capture time and coordinate frame in header.
std_msgs/Header header
# 3D corner coordinates in metres, expressed in header.frame_id.
geometry_msgs/Point left_top
geometry_msgs/Point right_top
geometry_msgs/Point left_down
geometry_msgs/Point right_down
# Pixel coordinates in the same order: LT(u,v), RT(u,v), LD(u,v), RD(u,v).
int32[8] pixel_corners_uv
# Detector confidence score for the rack bounding box.
float32 confidence

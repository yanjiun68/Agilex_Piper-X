import math

from geometry_msgs.msg import PoseStamped

from piper_pick_place.gpsr_manipulation_adapter import pose_is_specified


def test_default_pose_is_not_an_explicit_place_target():
    assert not pose_is_specified(PoseStamped())


def test_nonempty_or_invalid_pose_is_explicit():
    pose = PoseStamped()
    pose.header.frame_id = 'arm_base_link'
    assert pose_is_specified(pose)

    pose = PoseStamped()
    pose.pose.position.x = 0.1
    assert pose_is_specified(pose)

    pose = PoseStamped()
    pose.pose.position.x = math.nan
    assert pose_is_specified(pose)

"""Start the camera-gated agx_point_seat workflow."""
from agx_arm_ctrl.view_launch import compose_ready_bringup
from agx_point_seat.launch_components import perception, robot, task


def generate_launch_description():
    """Compose robot, ready pose, perception, and task launch descriptions."""
    # compose_ready_bringup gates perception/tasks until the arm reaches ready.yaml
    # and the wrist RealSense under /arm_camera/arm_camera is available.
    return compose_ready_bringup(
        package='agx_point_seat',
        robot=robot.generate_launch_description,
        perception=perception.generate_launch_description,
        task=task.generate_launch_description,
        ready_file='ready.yaml', camera='/arm_camera/arm_camera',
        pose='ready', ready_topic='',
    )

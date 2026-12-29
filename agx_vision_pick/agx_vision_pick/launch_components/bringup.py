"""Start the camera-gated agx_vision_pick workflow."""
from agx_arm_ctrl.view_launch import compose_ready_bringup
from agx_vision_pick.launch_components import perception, robot, task


def generate_launch_description():
    return compose_ready_bringup(
        package='agx_vision_pick',
        robot=robot.generate_launch_description,
        perception=perception.generate_launch_description,
        task=task.generate_launch_description,
        ready_file='ready.yaml', camera='/camera/camera',
        pose='ready', ready_topic='/agx_pick/ready_state_reached',
    )

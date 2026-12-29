"""Start the camera-gated piper_serve workflow."""
from agx_arm_ctrl.view_launch import compose_ready_bringup
from piper_serve.launch_components import perception, robot, task


def generate_launch_description():
    """Compose robot, perception, and task launches gated on camera and ready state."""
    return compose_ready_bringup(
        package='piper_serve',
        robot=robot.generate_launch_description,
        perception=perception.generate_launch_description,
        task=task.generate_launch_description,
        ready_file='wipe_ready.yaml', camera='/camera/camera',
        pose='wipe_ready', ready_topic='/agx_wipe_table/ready_state_reached',
    )

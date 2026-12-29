"""统一管理 workflow 的 ROS Action 生命周期。"""
import uuid

import rclpy


class WorkflowRunner:
    """Action 与 workflow 之间的桥接层：同一时间只允许一个机械臂流程执行。"""

    def __init__(self, node):
        self._node = node

    def execute(self, goal_handle, action_type, workflow):
        """Run one workflow under exclusive ownership, handling cancellation and failure recovery."""
        node = self._node
        operation_name = workflow.operation_name
        with node.motion_lock:
            # 防止两个 Action 同时向同一机械臂发送运动命令。
            if node.running or node.active_action_goal_handle is not None:
                result = node.action_result(action_type, False, 'GOAL_ACCEPTANCE', 'motion busy')
                goal_handle.abort()
                return result
            node.active_action_goal_handle = goal_handle
            node.active_action_feedback_type = action_type.Feedback
            node.action_last_step = f'{operation_name.upper()}_PRECHECK'
            node.action_completion_event.clear()
            node.active_workflow_name = operation_name
            node.active_workflow_id = uuid.uuid4().hex
        node.trace_workflow_event('ACTION_ACCEPTED')
        try:
            accepted, reason = workflow.begin()
            if not accepted:
                goal_handle.abort()
                return node.action_result(action_type, False, node.action_last_step, reason)
            if goal_handle.is_cancel_requested:
                node.action_cancel_callback(goal_handle)
            while rclpy.ok() and not node.action_completion_event.wait(timeout=0.05):
                if goal_handle.is_cancel_requested:
                    node.action_cancel_callback(goal_handle)
            state = node.action_terminal_state
            stage = node.stage
            if goal_handle.is_cancel_requested or node.cancelled:
                goal_handle.canceled()
                return node.action_result(
                    action_type, False, node.action_last_step,
                    f'{operation_name} cancelled by client')
            if workflow.succeeded(state, stage):
                goal_handle.succeed()
                node.trace_workflow_event('ACTION_SUCCEEDED')
                return node.action_result(action_type, True)
            failed_step = node.action_last_step
            reason = node.failure_reason(state, operation_name)
            # 流程失败时尝试回到安全观察位，再向 Action 客户端报告失败。
            recovery_reason = node.recover_failed_task_to_watch_front()
            if recovery_reason:
                reason = f'{reason}; watch_front recovery failed: {recovery_reason}'
            else:
                reason = f'{reason}; returned to watch_front with gripper unchanged'
            if goal_handle.is_cancel_requested or node.cancelled:
                goal_handle.canceled()
                return node.action_result(
                    action_type, False, failed_step,
                    f'{operation_name} cancelled by client during failure recovery')
            goal_handle.abort()
            node.trace_workflow_event('ACTION_ABORTED', reason=reason)
            return node.action_result(action_type, False, failed_step, reason)
        finally:
            # 无论成功、失败或取消，都释放 Action 占用状态。
            with node.motion_lock:
                node.active_action_goal_handle = None
                node.active_action_feedback_type = None
                node.active_workflow_name = ''
                node.active_workflow_id = ''

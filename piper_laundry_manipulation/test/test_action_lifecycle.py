from threading import Event, Lock

from piper_laundry_manipulation.services.workflow_runner import WorkflowRunner


class Goal:
    is_cancel_requested = False

    def __init__(self):
        self.succeeded = False
        self.aborted = False

    def succeed(self):
        self.succeeded = True

    def abort(self):
        self.aborted = True

    def canceled(self):
        raise AssertionError('the test workflow is not cancelled')


class Action:
    class Feedback:
        pass


class Node:
    def __init__(self):
        self.motion_lock = Lock()
        self.running = False
        self.cancelled = False
        self.active_action_goal_handle = None
        self.active_action_feedback_type = None
        self.active_workflow_name = ''
        self.active_workflow_id = ''
        self.action_last_step = 'IDLE'
        self.action_completion_event = Event()
        self.action_terminal_state = 'IDLE'
        self.stage = 'IDLE'

    @staticmethod
    def action_result(_action_type, reached, failed_step='', reason=''):
        return {'goal_reached': reached, 'failed_step': failed_step, 'reason': reason}

    @staticmethod
    def action_cancel_callback(_goal):
        raise AssertionError('the test workflow is not cancelled')

    @staticmethod
    def failure_reason(_state, _name):
        return 'unexpected failure'

    @staticmethod
    def recover_failed_task_to_watch_front():
        return ''

    @staticmethod
    def trace_workflow_event(_event, **_details):
        pass


class Workflow:
    operation_name = 'test'

    def __init__(self, node):
        self.node = node

    def begin(self):
        self.node.stage = 'IDLE'
        self.node.action_terminal_state = 'TEST_DONE'
        self.node.action_completion_event.set()
        return True, ''

    @staticmethod
    def succeeded(state, stage):
        return state == 'TEST_DONE' and stage == 'IDLE'


def test_runner_returns_success_and_releases_the_active_goal():
    node = Node()
    goal = Goal()
    result = WorkflowRunner(node).execute(goal, Action, Workflow(node))

    assert result['goal_reached'] is True
    assert goal.succeeded is True
    assert node.active_action_goal_handle is None

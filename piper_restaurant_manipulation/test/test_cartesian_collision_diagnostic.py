"""Safety checks for plan-only Cartesian collision diagnosis."""
from types import SimpleNamespace as S

from piper_restaurant_manipulation.motion import MotionMixin
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes, RobotTrajectory


class Logger:

    def __init__(self):
        self.warnings = []

    def warn(self, message):
        self.warnings.append(message)


class CartesianClient:

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def wait_for_service(self, timeout_sec):
        return True

    def call_async(self, request):
        self.requests.append(request)
        return next(self.responses)


def response(fraction):
    return S(error_code=S(val=MoveItErrorCodes.SUCCESS), fraction=fraction,
             solution=RobotTrajectory())


class Host(MotionMixin):
    """Minimal MotionMixin host that fails if execute_client is ever touched."""

    def __init__(self, responses):
        self.cancelled = False
        self.cartesian_client = CartesianClient(responses)
        self.execute_client = S(
            wait_for_server=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError('diagnostic trajectory must never be executed')))
        self.logger = Logger()
        self.params = {
            'arm_group': 'arm',
            'end_effector_link': 'tcp_link',
            'cartesian_step_m': 0.005,
            'cartesian_jump_threshold': 0.0,
            'cartesian_min_fraction': 0.95,
        }

    def get_parameter(self, name):
        return S(value=self.params[name])

    def get_clock(self):
        return S(now=lambda: S(to_msg=lambda: Time()))

    def wait_future(self, value, _timeout):
        return value

    def get_logger(self):
        return self.logger


def test_low_collision_aware_fraction_gets_plan_only_comparison():
    # Verify a collision-blocked path triggers a non-executed diagnostic plan without collision checks.
    host = Host([response(0.75), response(1.0)])
    destination = PoseStamped()
    destination.header.frame_id = 'arm_base_link'

    assert host.move_cartesian(destination) is False
    assert [request.avoid_collisions
            for request in host.cartesian_client.requests] == [True, False]
    assert any('PLAN_ONLY_NOT_EXECUTED' in text and
               'true fraction=0.750' in text and
               'false fraction=1.000' in text
               for text in host.logger.warnings)
    assert any('planning-scene collision checking is blocking' in text
               for text in host.logger.warnings)


def test_two_low_fractions_report_ik_or_joint_limit_possibility():
    # Verify incomplete paths even with collisions disabled direct diagnosis to IK/joint limits.
    host = Host([response(0.75), response(0.80)])

    assert host.move_cartesian(PoseStamped()) is False
    assert any('inspect IK/joint limits' in text for text in host.logger.warnings)

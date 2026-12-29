#!/usr/bin/env python3
"""终端选物入口：输入物品后 Coordinator 会自动前往对应观察位置并锁定目标。"""
import json
import sys
import threading

import rclpy
from piper_restaurant_manipulation_interfaces.srv import SelectObject
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def selection_prompt(choices):
    """生成所有终端入口共用的选物提示文字。"""
    return f'Please type what you want AgileX to grab ({choices}; quit to exit): '


class SelectionResetPrompt:
    """在 release/reset 完成、再次允许选物时重新打印提示。"""

    def __init__(self, choices, output=print):
        self.choices = choices
        self.output = output
        self.had_selection = False
        self.reset_pending = False
        self.idle = False

    def print_if_reset_complete(self):
        """不论两个 topic 的到达顺序，都等待两者确认 reset 完成后才打印。"""
        if not self.reset_pending or not self.idle:
            return
        self.had_selection = False
        self.reset_pending = False
        self.output(
            '\nReset complete; another object can now be selected.\n' +
            selection_prompt(self.choices), end='', flush=True)

    def on_selection(self, message):
        """追踪 Coordinator 是否已清空上一轮选中的物品。"""
        if str(message.data).strip():
            self.had_selection = True
            self.reset_pending = False
            return
        if not self.had_selection:
            return
        self.reset_pending = True
        self.print_if_reset_complete()

    def on_state(self, message):
        """等待最终 IDLE，确保提示出现在所有 reset 日志之后。"""
        self.idle = str(message.data).strip() == 'IDLE'
        self.print_if_reset_complete()


def main(args=None):
    """读取 catalog 后循环读取键盘输入，并将选物请求交给 Coordinator。"""
    rclpy.init(args=args)
    node = Node('agx_restaurant_object_selector')
    select = node.create_client(SelectObject, '/agx_restaurant/select_object')
    prompt_node = None
    prompt_thread = None
    stop_prompt_monitor = threading.Event()
    try:
        catalog = {}

        def on_catalog(message):
            """解析 Coordinator 的持久 JSON catalog；格式错误时保留上一份有效目录。"""
            nonlocal catalog
            try:
                catalog = json.loads(message.data)
            except json.JSONDecodeError:
                node.get_logger().error('Received invalid restaurant object catalog')

        # catalog/selection/state 都须让晚启动的终端读到最后状态。
        selection_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(
            String, '/agx_restaurant/object_catalog', on_catalog, selection_qos)
        while rclpy.ok() and not catalog:
            node.get_logger().info('Waiting for restaurant coordinator ...')
            rclpy.spin_once(node, timeout_sec=1.0)
        if not catalog:
            raise RuntimeError('could not read object registry')
        objects = catalog
        choices = '/'.join(name + ('' if value['enabled'] else '[disabled]')
                           for name, value in objects.items())
        prompt_node = Node('agx_restaurant_selector_reset_prompt')
        prompt_tracker = SelectionResetPrompt(choices)
        prompt_node.create_subscription(
            String, '/agx_restaurant/selected_object',
            prompt_tracker.on_selection, selection_qos)
        prompt_node.create_subscription(
            String, '/agx_restaurant/grab/state',
            prompt_tracker.on_state, selection_qos)

        def monitor_selection_reset():
            """独立 spin reset 提示节点，避免 stdin 的阻塞读取阻止 topic 更新。"""
            while rclpy.ok() and not stop_prompt_monitor.is_set():
                rclpy.spin_once(prompt_node, timeout_sec=0.10)

        prompt_thread = threading.Thread(
            target=monitor_selection_reset, daemon=True)
        prompt_thread.start()
        while rclpy.ok():
            print(selection_prompt(choices), end='', flush=True)
            typed = sys.stdin.readline()
            if not typed or typed.strip().lower() in ('quit', 'exit', 'q'):
                break
            if not select.wait_for_service(timeout_sec=2.0):
                print('Selection service unavailable.', flush=True)
                continue
            request = SelectObject.Request()
            request.object_name = typed.strip()
            future = select.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
            if not future.done():
                print('Selection timed out.', flush=True)
                continue
            reply = future.result()
            print(reply.message, flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stop_prompt_monitor.set()
        if prompt_thread is not None:
            prompt_thread.join(timeout=0.50)
        if prompt_node is not None:
            prompt_node.destroy_node()
        node.destroy_node()
        rclpy.try_shutdown()

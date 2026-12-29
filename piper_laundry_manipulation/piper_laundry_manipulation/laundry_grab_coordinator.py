"""Compatibility import for the workflow coordinator entry point."""

from piper_laundry_manipulation.nodes.workflow_node import LaundryGrabCoordinator, main

__all__ = ['LaundryGrabCoordinator', 'main']

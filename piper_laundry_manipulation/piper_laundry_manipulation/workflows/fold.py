"""Fold workflow adapter during the first migration.

The calibrated Fold path remains in the legacy implementation because it has
many robot-specific Cartesian phases.  This adapter gives it the same Action
lifecycle boundary as the migrated workflows without changing its behaviour.
"""


class FoldWorkflow:
    """Adapter exposing the coordinator's legacy Fold routine through WorkflowRunner."""

    operation_name = 'fold'

    def __init__(self, node):
        self._node = node

    def begin(self):
        """Delegate Fold startup checks and background launch to the coordinator."""
        return self._node.begin_fold()

    @staticmethod
    def succeeded(state, stage):
        """Return true once the garment is released and the arm is back at home."""
        return state == 'FOLD_CRUMPLED_SHIRT_RELEASED_AT_HOME' and stage == 'IDLE'

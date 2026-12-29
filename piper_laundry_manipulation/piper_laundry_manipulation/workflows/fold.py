"""Fold workflow adapter during the first migration.

The calibrated Fold path remains in the legacy implementation because it has
many robot-specific Cartesian phases.  This adapter gives it the same Action
lifecycle boundary as the migrated workflows without changing its behaviour.
"""


class FoldWorkflow:
    operation_name = 'fold'

    def __init__(self, node):
        self._node = node

    def begin(self):
        return self._node.begin_fold()

    @staticmethod
    def succeeded(state, stage):
        return state == 'FOLD_CRUMPLED_SHIRT_RELEASED_AT_HOME' and stage == 'IDLE'

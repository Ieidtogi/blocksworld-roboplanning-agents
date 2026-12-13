"""Calibration and setup steps as plain functions: they take the arm, camera and config, and return data. They don't
print or prompt. The CLI scripts and the GUI's setup wizard both call these, so there is one implementation."""


class StepError(Exception):
    """A step can't go on; the message says why and what to do."""

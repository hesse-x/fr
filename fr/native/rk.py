"""Stage scheduling for native kernels that fuse the residual and RK update."""

from ..time import ssprk43_stages


def advance_ssprk43(state, t, dt, outputs, advance_stage):
    """Apply four stages, returning False if a backend rejects a trial stage.

    The caller owns the output buffers. A stage callback receives the original
    state, current state, and next buffer, followed by the RK stage metadata.
    """
    current = state
    for index, ((time, coefficient, blend), output) in enumerate(
            zip(ssprk43_stages(t, dt), outputs, strict=True)):
        if not advance_stage(state, current, output, index, time, coefficient, blend):
            return False
        current = output
    return True

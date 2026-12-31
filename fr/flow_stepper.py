"""Shared time loop for three-dimensional compressible flow."""
from collections import deque
import math

import torch


class FlowStepper:
    """Own the state buffers and CFL estimate for one run.

    Native inputs must be writable SoA tensors. The initial state and yielded
    states are borrowed for reuse. Clone a state to keep it beyond the next
    advance. The Torch reference path uses the model's allocating RK callable.
    """

    def __init__(self, kernel, state, cfl, *, time=0., step=0, torch_model=None,
                 history_steps=0, on_invalid=None):
        self.kernel, self.cfl = kernel, cfl
        self.state, self.time, self.step = state, time, step
        self.torch_model = torch_model
        self.on_invalid = on_invalid
        self.previous = self.previous_time = None
        self.dt = self.next_dt = None
        self.retries = 0
        self._out = torch.empty_like(state) if torch_model is None else None
        self.history = deque(maxlen=history_steps)
        if history_steps:
            self.history.append(dict(step=step, time=time, dt=None, U=state))

    def _invalid(self, state, step, stage, dt=None):
        if self.on_invalid is not None:
            self.on_invalid(state, step, stage, dt)
        raise RuntimeError(f'nonphysical state on step {step} during {stage}')

    def scan(self):
        """Refresh the CFL estimate and any cached residual after a state edit."""
        if self.torch_model is None:
            valid, limit = self.kernel.scan(self.state, self.cfl, t=self.time)
        else:
            valid = self.torch_model.eq.valid(self.state)
            limit = self.torch_model.timestep(self.state, self.cfl, t=self.time) if valid else None
        if not valid:
            self._invalid(self.state, self.step, 'input scan')
        self.next_dt = limit

    def replace_state(self, state):
        """Install a perturbed state without modifying the accepted history."""
        self.state = state
        self.next_dt = None

    def advance(self, *, endpoint=math.inf, max_dt=None, integral=None):
        """Commit one accepted step. Only mapped filtered trials support retries."""
        if self.next_dt is None:
            self.scan()
        dt = min(self.next_dt, endpoint-self.time)
        if max_dt is not None:
            dt = min(dt, max_dt)
        self.retries = 0
        while True:
            if not math.isfinite(dt) or dt <= 0 or self.time+dt == self.time:
                raise RuntimeError(f'invalid time step at step {self.step}, t={self.time:g}')
            self.dt = dt
            if self.torch_model is None:
                args = () if integral is None else (integral,)
                candidate, valid, limit = self.kernel.advance_finish(
                    self.state, self.time, dt, self.cfl, *args, out=self._out)
            else:
                if integral is not None:
                    raise ValueError('fused moments require a native stepper')
                candidate = self.kernel(self.state, self.time, dt)
                valid, limit = self.torch_model.eq.valid(candidate), None
            if valid:
                break
            if integral is None and getattr(self.kernel, 'supports_retry', False) and 0 < limit < dt:
                self.retries += 1
                dt = limit
                continue
            self._invalid(candidate, self.step+1, 'completed SSPRK43 output', dt)

        self.previous, self.previous_time = self.state, self.time
        self.state, self.time = candidate, min(self.time+dt, endpoint)
        self.step += 1
        self.next_dt = limit
        if self.torch_model is None:
            # A rejected trial must leave every diagnostic history entry intact.
            if not self.history.maxlen:
                self._out = self.previous
            elif len(self.history) == self.history.maxlen:
                self._out = self.history.popleft()['U']
            else:
                self._out = torch.empty_like(candidate)
        if self.history.maxlen:
            self.history.append(dict(step=self.step, time=self.time, dt=dt, U=candidate))
        return dt

    def steps(self, *, final_time=math.inf, max_steps=None, max_dt=None,
              next_event=None, integral=None, sample_start_step=0):
        """Yield state, time, absolute step and dt at each accepted step.

        next_event(t) supplies the next sampling or snapshot time. The caller
        can change that schedule between yields. Step limits are absolute.
        """
        while self.time < final_time and (max_steps is None or self.step < max_steps):
            endpoint = final_time
            if next_event is not None:
                event = next_event(self.time)
                if event > self.time:
                    endpoint = min(endpoint, event)
            dt = self.advance(endpoint=endpoint, max_dt=max_dt,
                              integral=integral if self.step >= sample_start_step else None)
            yield self.state, self.time, self.step, dt

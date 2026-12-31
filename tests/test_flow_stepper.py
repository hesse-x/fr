"""Accepted-step scheduling shared by the three-dimensional flow cases."""
import unittest
from unittest.mock import Mock

import torch

from fr.flow_stepper import FlowStepper


class FlowStepperTests(unittest.TestCase):
    def test_restart_events_sampling_and_perturbation(self):
        kernel = Mock()
        kernel.scan.side_effect = [(True, 1.), (True, .125)]
        samples = []

        def advance(state, t, dt, cfl, integral=None, *, out):
            out.copy_(state + dt)
            if integral is not None:
                samples.append((t, dt))
                integral.add_(dt)
            return out, True, 1.

        kernel.advance_finish.side_effect = advance
        flow = FlowStepper(kernel, torch.zeros(1), .3, time=2., step=10)
        total = torch.zeros(1)
        event = 2.25
        times = []
        for state, t, step, dt in flow.steps(final_time=3., max_steps=15, max_dt=.5,
                                             next_event=lambda now: event,
                                             integral=total, sample_start_step=11):
            times.append((step, t, dt))
            if step == 11:
                flow.replace_state(state + 1.)
                event = 2.5
        self.assertEqual(times, [(11, 2.25, .25), (12, 2.375, .125),
                                 (13, 2.5, .125), (14, 3., .5)])
        self.assertEqual(kernel.scan.call_count, 2)
        self.assertEqual(samples, [(2.25, .125), (2.375, .125), (2.5, .5)])
        self.assertEqual(total.item(), .75)
        self.assertEqual(flow.state.item(), 2.)

    def test_invalid_trial_does_not_commit_or_retry_with_moments(self):
        kernel = Mock(supports_retry=True)
        kernel.scan.return_value = True, .25
        kernel.advance_finish.return_value = torch.zeros(1), False, .125
        initial = torch.ones(1)
        flow = FlowStepper(kernel, initial, .3, time=1., step=2, history_steps=2)
        with self.assertRaisesRegex(RuntimeError, 'nonphysical state on step 3'):
            flow.advance(integral=torch.zeros(1))
        kernel.advance_finish.assert_called_once()
        self.assertIs(flow.state, initial)
        self.assertEqual((flow.time, flow.step, len(flow.history)), (1., 2, 1))

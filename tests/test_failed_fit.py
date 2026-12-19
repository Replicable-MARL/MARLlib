# MIT License

# Copyright (c) 2023 Replicable-MARL

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import unittest
from marllib import marl
import ray


class TestFailedFit(unittest.TestCase):

    def test_fit_after_failed_fit(self):
        # QMIX needs discrete actions, so this run fails before training starts
        env = marl.make_env(environment_name="mpe", map_name="simple_spread", continuous_actions=True)
        algo = marl.algos.qmix(hyperparam_source="test")
        model = marl.build_model(env, algo, {"core_arch": "gru", "encode_layer": "8-8"})
        with self.assertRaisesRegex(ValueError, "-qmix- only supports discrete action space"):
            algo.fit(env, model, stop={"training_iteration": 1}, local_mode=True, num_gpus=0,
                     num_workers=2, share_policy="all", checkpoint_end=False)
        self.assertFalse(ray.is_initialized())

        # the next run in the same process can start Ray again
        env = marl.make_env(environment_name="mpe", map_name="simple_spread")
        algo = marl.algos.mappo(hyperparam_source="test")
        model = marl.build_model(env, algo, {"core_arch": "mlp", "encode_layer": "8-8"})
        algo.fit(env, model, stop={"training_iteration": 1}, local_mode=True, num_gpus=0,
                 num_workers=2, share_policy="group", checkpoint_end=False)

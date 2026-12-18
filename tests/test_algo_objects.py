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
from copy import deepcopy
from marllib import marl


class TestAlgoObjects(unittest.TestCase):

    def test_calls_return_separate_objects(self):
        algo_a = marl.algos.mappo(hyperparam_source="test", lr=0.001)
        algo_b = marl.algos.mappo(hyperparam_source="test", lr=0.0001)
        self.assertIsNot(algo_a, algo_b)
        self.assertEqual(algo_a.algo_parameters["algo_args"]["lr"], 0.001)
        self.assertEqual(algo_b.algo_parameters["algo_args"]["lr"], 0.0001)

    def test_fit_keeps_env_config(self):
        env = marl.make_env(environment_name="mpe", map_name="simple_spread")
        env_config = deepcopy(env[1])
        algo = marl.algos.mappo(hyperparam_source="test")
        model = marl.build_model(env, algo, {"core_arch": "mlp", "encode_layer": "8-8"})
        algo.fit(env, model, stop={"training_iteration": 1}, local_mode=True, num_gpus=0,
                 num_workers=2, share_policy="individual", checkpoint_end=False)
        self.assertEqual(env[1], env_config)

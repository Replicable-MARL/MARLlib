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
from unittest import mock
from marllib import marl


class TestCommandLineArgs(unittest.TestCase):

    def test_env_and_ray_args(self):
        argv = ["train.py", "--env_args.max_cycles=30", "--env_args.continuous_actions=True",
                "--ray_args.local_dir=/tmp/marllib.results", "--ray_args.num_workers=2", "--ray_args.num_gpus=0.5",
                "--ray_args.local_mode=False", "--ray_args.share_policy=all"]
        with mock.patch.object(marl, "SYSPARAMs", argv):
            env, config = marl.make_env(environment_name="mpe", map_name="simple_spread")
        self.assertEqual(config["env_args"]["max_cycles"], 30)
        self.assertIs(config["env_args"]["continuous_actions"], True)
        self.assertEqual(config["local_dir"], "/tmp/marllib.results")
        self.assertEqual(config["num_workers"], 2)
        self.assertEqual(config["num_gpus"], 0.5)
        self.assertIs(config["local_mode"], False)
        self.assertEqual(config["share_policy"], "all")

    def test_flag_and_string_default(self):
        with mock.patch.object(marl, "SYSPARAMs", ["train.py", "--ray_args.local_mode", "--ray_args.local_dir=2023"]):
            config = marl.set_ray({})
        self.assertIs(config["local_mode"], True)
        # the default of local_dir is a string, so the value is not turned into a number
        self.assertEqual(config["local_dir"], "2023")

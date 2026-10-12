#!/usr/bin/env python3

# Copyright 2026 Stanford University, NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from unittest.mock import Mock

import legion_spy as spy


class ProjectionArgumentsTest(unittest.TestCase):
    def setUp(self):
        self.state = spy.State(None, False, False, True, False, False, False)
        self.func = self.state.get_projection_function(7)
        self.func.set_depth(1)
        self.func.set_invertible(False)
        self.req = spy.Requirement(self.state, 0, True, None, None, 1, None,
                                   spy.READ_WRITE, spy.EXCLUSIVE, 0, None)
        self.op = self.state.get_operation(1)
        self.op.add_requirement(self.req)

    def parse(self, record):
        line = '[0 - abc] {3}{legion_spy}: ' + record + '\n'
        self.assertTrue(spy.parse_legion_spy_line(line, self.state))

    def test_legacy_projection_record(self):
        self.parse('Logical Requirement Projection 1 0 7')
        self.assertIs(self.req.projection_function, self.func)
        self.assertEqual(self.req.projection_args_hash, 0)

    def test_argument_hash_and_duplicate_records(self):
        # Exercise the entire unsigned 64-bit range and shard duplicates.
        record = 'Logical Requirement Projection 1 0 7 18446744073709551615'
        self.parse(record)
        self.parse(record)
        self.assertIs(self.req.projection_function, self.func)
        self.assertEqual(self.req.projection_args_hash, (1 << 64) - 1)
        with self.assertRaises(AssertionError):
            self.parse('Logical Requirement Projection 1 0 7 42')

    def test_zero_hash_matches_legacy_record(self):
        self.parse('Logical Requirement Projection 1 0 7 0')
        self.parse('Logical Requirement Projection 1 0 7')

    def test_function_metadata_shared_across_argument_hashes(self):
        self.parse('Logical Requirement Projection 1 0 7 42')
        other_req = spy.Requirement(self.state, 1, True, None, None, 1, None,
                                    spy.READ_WRITE, spy.EXCLUSIVE, 0, None)
        self.op.add_requirement(other_req)
        self.parse('Logical Requirement Projection 1 1 7 43')
        self.parse('Projection Function 7 1 1')
        self.assertIs(other_req.projection_function, self.req.projection_function)
        self.assertTrue(other_req.projection_function.invertible)
        self.assertNotEqual(other_req.projection_args_hash,
                            self.req.projection_args_hash)

    def check_epoch(self, old_hashes, new_hash, close_expected, old_func=None):
        self.req.set_projection_function(self.func, new_hash)
        shape = Mock()
        shape.get_dim.return_value = 1
        shape.dominates.return_value = True
        op = Mock()
        op.get_index_launch_shape.return_value = shape
        logical = spy.LogicalState(Mock(), None)
        old_func = self.func if old_func is None else old_func
        for args_hash in old_hashes:
            old_req = spy.Requirement(self.state, 0, True, None, None, 1, None,
                                      spy.READ_WRITE, spy.EXCLUSIVE, 0, None)
            old_req.set_projection_function(old_func, args_hash)
            logical.open_state(op, old_req, None)
        self.assertEqual(logical.projection_mode, spy.OPEN_READ_WRITE)
        # Isolate the decision to close from the later dependence checking.
        with unittest.mock.patch.object(spy.LogicalState, 'perform_close_operation',
                                        return_value=True) as perform_close:
            passed, closed = logical.siphon_logical_projection(
                op, self.req, False, [], True)
        self.assertTrue(passed)
        self.assertEqual(closed, close_expected)
        self.assertEqual(perform_close.called, close_expected)

    def test_identical_arguments_keep_projection_epoch_open(self):
        self.check_epoch([42, 42], 42, False)

    def test_different_arguments_close_projection_epoch(self):
        self.check_epoch([42], 43, True)

    def test_arguments_and_no_arguments_are_distinct(self):
        self.check_epoch([42], 0, True)

    def test_all_epoch_argument_hashes_are_checked(self):
        self.check_epoch([42, 43], 42, True)

    def test_different_functions_still_close_projection_epoch(self):
        other_func = self.state.get_projection_function(8)
        other_func.set_depth(1)
        self.check_epoch([42], 42, True, other_func)


if __name__ == '__main__':
    unittest.main()

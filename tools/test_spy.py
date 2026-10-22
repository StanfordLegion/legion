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

import contextlib
import io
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


class FullIndirectionTest(unittest.TestCase):
    def setUp(self):
        self.state = spy.State(None, False, False, False, False, False, False)
        self.fields = [spy.Field(None, index + 1) for index in range(4)]

    def point_set(self, values):
        points = spy.PointSet()
        for value in values:
            point = spy.Point(1)
            point.vals[0] = value
            points.add_point(point)
        return points

    def make_copy(self, uid, index_points=(0, 1), same_index_space=False):
        op = spy.Operation(self.state, uid)
        op.kind = spy.COPY_OP_KIND
        op.copy_kind = 3
        op.context = Mock()
        op.context.get_depth.return_value = 0
        op.context.find_enclosing_context_depth.return_value = 0
        op.mappings = {}
        # Data regions have different points from the indirection regions.
        domains = ((10, 11), (20, 21), index_points, index_points)
        for index, values in enumerate(domains):
            points = self.point_set(values)
            node = Mock()
            node.get_point_set.return_value = points
            node.index_space.get_point_set.return_value = points
            node.verify_physical_coherence.return_value = True
            node.perform_indirect_copy_verification.return_value = True
            node.verify_physical_postconditions.return_value = True
            privilege = spy.READ_WRITE if index == 1 else spy.READ_ONLY
            req = spy.Requirement(self.state, index, True, None, None,
                                  index + 1, node, privilege,
                                  spy.EXCLUSIVE, 0, None)
            req.fields.append(self.fields[index])
            op.add_requirement(req)
            instance = Mock()
            instance.is_virtual.return_value = False
            op.mappings[index] = {self.fields[index].fid: instance}
        if same_index_space:
            op.reqs[3].logical_node.index_space = \
                    op.reqs[2].logical_node.index_space
        # Keep copy lookup real while supplying the logged Realm copy metadata.
        copy = Mock()
        copy.src_fields = [self.fields[0]]
        copy.dst_fields = [self.fields[1]]
        copy.srcs = [None]
        copy.dsts = [None]
        copy.src_indirections = [0]
        copy.dst_indirections = [1]
        copy.redops = [0]
        copy.indirections.has_group_instance.return_value = True
        copy.indirections.has_indirect_instance.return_value = True
        copy.index_expr.get_index_space.return_value = \
                op.reqs[2].logical_node.index_space
        copy.index_expr.get_point_set.return_value = self.point_set(index_points)
        op.realm_copies = [copy]
        return op

    def verify(self, op, perform_checks=True):
        with contextlib.redirect_stdout(io.StringIO()):
            return op.perform_op_physical_verification(perform_checks)

    def check_verification_calls(self, op, copies, collective_src=False,
                                 collective_dst=False, perform_checks=True):
        local_copies = set(op.realm_copies)
        for index, req in op.reqs.items():
            verify = req.logical_node.perform_indirect_copy_verification
            verify.assert_called_once()
            args = verify.call_args[0]
            self.assertIs(args[0], op)
            self.assertEqual(args[2], perform_checks)
            collective = (index == 0 and collective_src) or \
                         (index == 1 and collective_dst)
            self.assertEqual(args[3], copies if collective else local_copies)
            self.assertEqual(args[4], req.logical_node.get_point_set())
            req.logical_node.verify_physical_postconditions.assert_called_once()

    def make_index_copy(self, collective_src, collective_dst):
        owner = spy.Operation(self.state, 100)
        owner.kind = spy.COPY_OP_KIND
        owner.copy_kind = 3
        owner.collective_src = collective_src
        owner.collective_dst = collective_dst
        for index in range(2):
            op = self.make_copy(index + 1)
            point = spy.Point(1)
            point.vals[0] = index
            owner.add_point_op(op, point)
        owner.reqs = op.reqs
        return owner

    def test_data_and_indirection_points(self):
        for same_index_space in (False, True):
            for perform_checks in (False, True):
                with self.subTest(same_index_space=same_index_space,
                                  checks=perform_checks):
                    op = self.make_copy(1, same_index_space=same_index_space)
                    self.assertTrue(self.verify(op, perform_checks))
                    self.check_verification_calls(op, set(op.realm_copies),
                                                  perform_checks=perform_checks)

    def test_empty_indirection(self):
        for same_index_space in (False, True):
            with self.subTest(same_index_space=same_index_space):
                op = self.make_copy(1, index_points=(),
                                    same_index_space=same_index_space)
                self.assertTrue(self.verify(op))
                for req in op.reqs.values():
                    req.logical_node.verify_physical_coherence.assert_not_called()
                    req.logical_node.perform_indirect_copy_verification.assert_not_called()

    def test_unmapped_copy(self):
        op = self.make_copy(1)
        op.mappings = None
        self.assertTrue(self.verify(op))
        for req in op.reqs.values():
            req.logical_node.perform_indirect_copy_verification.assert_not_called()

    def test_missing_copy_rejected(self):
        op = self.make_copy(1)
        op.realm_copies = []
        self.assertFalse(self.verify(op))

    def test_invalid_indirect_precondition_rejected(self):
        op = self.make_copy(1)
        op.reqs[0].logical_node.perform_indirect_copy_verification.return_value = False
        self.assertFalse(self.verify(op))
        op.reqs[1].logical_node.perform_indirect_copy_verification.assert_not_called()

    def test_collective_source_and_destination(self):
        for collective_src in (False, True):
            for collective_dst in (False, True):
                for perform_checks in (False, True):
                    with self.subTest(src=collective_src, dst=collective_dst,
                                      checks=perform_checks):
                        owner = self.make_index_copy(collective_src, collective_dst)
                        copies = {op.realm_copies[0]
                                  for op in owner.points.values()}
                        op = next(iter(owner.points.values()))
                        self.assertTrue(self.verify(op, perform_checks))
                        self.check_verification_calls(op, copies, collective_src,
                                                      collective_dst, perform_checks)
                        if (collective_src or collective_dst) and not perform_checks:
                            first, second = [point.realm_copies[0]
                                             for point in owner.points.values()]
                            first.indirections.exchange.assert_called_once_with(
                                second.indirections)
                            second.indirections.exchange.assert_called_once_with(
                                first.indirections)

    def test_collective_copy_lookup(self):
        owner = self.make_index_copy(True, True)
        copies = {op.realm_copies[0] for op in owner.points.values()}
        self.assertEqual(owner.find_collective_copies(0, True, *self.fields, 0), copies)


if __name__ == '__main__':
    unittest.main()

"""Host-only negative/positive contracts for the four isolated long RoPE nodes."""
import copy
import hashlib
import sys
import unittest

import basic_batch as b
import projector_packet as packet


class NeoXFalsePartial32Boundary4Tests(unittest.TestCase):
    nodes = b.ROUTINE_NEOXFALSE_PARTIAL32_LAYOUT_NODES

    def test_exact_four_source_derived_selectors(self):
        self.assertEqual(len(self.nodes), 4)
        self.assertEqual(len(set(self.nodes)), 4)
        self.assertTrue(b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes))
        self.assertEqual(hashlib.sha256(b.ROPE_TEST.read_bytes()).hexdigest(), b.SOURCES[str(b.ROPE_TEST)])
        self.assertNotIn('jittor', sys.modules)
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('jittor_core', sys.modules)

    def test_selector_id_bool_dtype_rotary_head_shape_mutations_rejected(self):
        variants = (
            n.replace('-False]', '-True]') for n in self.nodes
        )
        bad = list(variants)
        for replace in (
            ('dtype0-32-', 'dtype1-32-'),
            ('dtype0-32-', 'dtype0-None-'),
            ('-32-80-', '-32-64-'),
            ('-32-120-', '-32-256-'),
            ('-8192-5-', '-11-5-'),
            ('_get_batch_tensor_shape', '_get_flat_tensor_shape'),
        ):
            bad.extend(n.replace(*replace) for n in self.nodes)
        for node in bad:
            with self.subTest(node=node), self.assertRaises(RuntimeError):
                b.validate_routine_neoxfalse_partial32_layout_scope([node] if node in self.nodes else [node, *self.nodes[1:]])

    def test_order_duplicate_and_cross_scope_rejected(self):
        with self.assertRaises(RuntimeError):
            b.validate_routine_neoxfalse_partial32_layout_scope(tuple(reversed(self.nodes)))
        with self.assertRaises(RuntimeError):
            b.validate_routine_neoxfalse_partial32_layout_scope([*self.nodes[:3], self.nodes[2]])
        with self.assertRaises(RuntimeError):
            b.validate_routine_fullhead_scope(self.nodes)
        with self.assertRaises(RuntimeError):
            b.validate_layout_batch_scope(self.nodes)

    def test_callspec_roles_stride_and_memory_contract_are_bound(self):
        for node in self.nodes:
            original = copy.deepcopy(b.SPECS[node])
            try:
                b.SPECS[node]['callspec']['is_neox_style'] = True
                with self.assertRaises(RuntimeError):
                    b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes)
            finally:
                b.SPECS[node] = original
            original = copy.deepcopy(b.SPECS[node])
            try:
                b.SPECS[node]['roles']['input'] = [5, 8192, 17, 1]
                with self.assertRaises(RuntimeError):
                    b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes)
            finally:
                b.SPECS[node] = original
        for node in self.nodes:
            if '_get_padded_tensor_shape' not in node:
                continue
            original = copy.deepcopy(b.SPECS[node])
            try:
                b.SPECS[node]['expected_query_stride'][-1] = 2
                with self.assertRaises(RuntimeError):
                    b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes)
            finally:
                b.SPECS[node] = original
            original = copy.deepcopy(b.PARAMS[node])
            try:
                b.PARAMS[node]['memory_accounting']['allocator_peak_bytes'] = 1
                with self.assertRaises(RuntimeError):
                    b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes)
            finally:
                b.PARAMS[node] = original

    def test_only_existing_r112_site_and_original_assertions_allowed(self):
        original_hash = b.SOURCES[str(b.R112_LAYERS)]
        try:
            b.SOURCES[str(b.R112_LAYERS)] = '0' * 64
            with self.assertRaises(RuntimeError):
                b.validate_routine_neoxfalse_partial32_layout_scope(self.nodes)
        finally:
            b.SOURCES[str(b.R112_LAYERS)] = original_hash
        for node in self.nodes:
            spec = b.SPECS[node]
            self.assertEqual(spec['sites'], [97])
            self.assertEqual(spec['required_assertion_lines'], [108, 115])
            self.assertEqual(spec['compute_ops'], b.PRIOR_COMPUTE_OPS)

    def test_real_packet_scope_and_finite_budgets(self):
        config = dict(
            runner=str(b.ROOT / 'tools' / 'run_upstream_tests.py'),
            nodes=[dict(node=n) for n in self.nodes],
            core_load_attempts=4,
            pooler_worker_attempts=4,
            batch_worker_attempts=4,
            batch_device_timeout_seconds=3600,
            test_timeout_seconds=180,
            controller_timeout_seconds=210,
            retries=0,
            core_build_attempts=0,
            environment={'JT_BUILD_NVCC_FLAGS': ''},
            verification_contract='ONE_FULL_PRELOCK_BATCH_BOUNDARY_WITH_CRITICAL_NODE_BOUNDARIES_V1',
        )
        packet.validate_scope(config)
        for bad in (
            dict(config, nodes=[*config['nodes'], config['nodes'][0]]),
            dict(config, core_load_attempts=5),
            dict(config, batch_worker_attempts=3),
            dict(config, core_build_attempts=1),
            dict(config, retries=1),
            dict(config, test_timeout_seconds=240),
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                packet.validate_scope(bad)


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""CPU-only parser contract tests; run with unittest discovery."""

import json
import math
import io
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock
import parse_ep_bench
import subprocess
import sys
import unittest
from pathlib import Path

from parse_ep_bench import observations_from_log

HERE = Path(__file__).resolve().parent
LOW_LATENCY = (HERE / 'fixtures/low_latency_log.log').read_text()
HIGH_THROUGHPUT = (HERE / 'fixtures/high_throughput_log.log').read_text()


class EpBenchParserTest(unittest.TestCase):
    def metrics(self, text):
        return {row['name']: row for row in observations_from_log(text)}

    def test_low_latency_measurements_and_units(self):
        metrics = self.metrics(LOW_LATENCY)
        self.assertEqual(metrics['host.dispatch.latency.avg']['value'], 61.41)
        self.assertEqual(metrics['kernel.combine.latency.avg']['value'], 65.00)
        self.assertNotIn('kernel.total.latency.avg', metrics)
        self.assertEqual(metrics['host.dispatch.bus_bandwidth.min']['value'], 150.99)
        self.assertEqual(metrics['payload.dispatch.bytes']['value'], 9630000)
        self.assertEqual(metrics['setup.group_creation.avg']['unit'], 'ms')
        self.assertEqual(metrics['memory.ep_induced_delta']['unit'], 'MB')

    def test_high_throughput_bandwidth_kernel_and_payload(self):
        metrics = self.metrics(HIGH_THROUGHPUT)
        self.assertEqual(metrics['host.dispatch.recv.total_bandwidth']['value'], 210.10)
        self.assertEqual(metrics['host.combine.send.rdma_bandwidth']['value'], 70)
        self.assertEqual(metrics['kernel.dispatch_epilogue.latency']['value'], 4)
        self.assertEqual(metrics['kernel.unfused_sync.tail']['value'], 1.5)
        self.assertEqual(metrics['payload.rdma_recv.tokens']['value'], 35)
        self.assertEqual(metrics['update.kernel']['value'], 7)

    def test_regression_metrics_reflect_actual_algorithm_output(self):
        for log in (LOW_LATENCY, HIGH_THROUGHPUT):
            metrics = self.metrics(log)
            for phase in ('dispatch', 'combine', 'total'):
                self.assertIn(f'host.{phase}.latency.avg', metrics)
            for phase in ('dispatch', 'combine'):
                self.assertIn(f'kernel.{phase}.latency.avg', metrics)
        self.assertIn('kernel.total.latency.avg', self.metrics(HIGH_THROUGHPUT))
        self.assertNotIn('kernel.total.latency.avg', self.metrics(LOW_LATENCY))

    def test_expert_dimensions_are_scalar_and_validation_is_excluded(self):
        for row in observations_from_log(LOW_LATENCY):
            dimensions = row['dimensions']
            self.assertEqual(dimensions['experts_total'], 256)
            self.assertEqual(dimensions['experts_local'], 32)
            self.assertNotIn('experts', dimensions)
            self.assertFalse(any(key.startswith('validation_') for key in dimensions))
            self.assertTrue(all(isinstance(value, (str, bool, int, float))
                                for value in dimensions.values()))

    def test_multiple_reports_keep_distinct_report_indices(self):
        rows = observations_from_log(LOW_LATENCY + '\n' + HIGH_THROUGHPUT)
        self.assertEqual({row['dimensions']['report_index'] for row in rows}, {0, 1})
        keys = {(row['name'], row['unit'], json.dumps(row['dimensions'], sort_keys=True))
                for row in rows}
        self.assertEqual(len(keys), len(rows))

    def test_missing_or_truncated_reports_fail(self):
        truncated = '=== NCCL EP Performance Benchmark ===\nConfiguration:\n  Ranks: 8\n'
        for log in ('', 'ordinary test output', truncated, LOW_LATENCY + truncated):
            with self.subTest(log=log[-60:]), self.assertRaises(ValueError):
                observations_from_log(log)

    def test_non_finite_measurements_fail(self):
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            observations_from_log(LOW_LATENCY.replace('avg=61.41 us', 'avg=1e999 us'))

    def test_negative_memory_delta_is_preserved(self):
        metrics = self.metrics(LOW_LATENCY.replace('+2390.00 MB', '-12.00 MB'))
        self.assertEqual(metrics['memory.ep_induced_delta']['value'], -12)
        self.assertEqual(metrics['memory.ep_induced_delta']['unit'], 'MB')

    def test_duplicate_measurements_fail(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate metric'):
            observations_from_log(LOW_LATENCY.replace(
                'Dispatch:  avg=61.41 us, min=56.90 us, max=105.70 us',
                'Dispatch: avg=61.41 us\nDispatch: avg=62.00 us',
            ))

    def test_current_scale_out_bandwidth_and_effective_payload(self):
        metrics = self.metrics((HERE / 'fixtures/current_high_throughput.log').read_text())
        self.assertEqual(metrics['host.dispatch.recv.scale_out_bandwidth']['value'], 59.9)
        self.assertEqual(metrics['host.combine.send.scale_out_bandwidth']['value'], 70)
        self.assertEqual(metrics['payload.dispatch.scale_out_recv.tokens']['value'], 35)
        self.assertEqual(metrics['payload.dispatch.nvl_send.bytes']['value'], 20000000)
        self.assertEqual(len([key for key in metrics if key.startswith('payload.dispatch.')]), 12)
        # The contemporary output is not relabeled as the old RDMA byte model.
        self.assertNotIn('host.dispatch.recv.rdma_bandwidth', metrics)

    def test_current_latency_percentiles(self):
        metrics = self.metrics((HERE / 'fixtures/current_low_latency.log').read_text())
        self.assertEqual(metrics['host.dispatch.latency.p50']['value'], 60)
        self.assertEqual(metrics['host.dispatch.latency.p99']['value'], 100)

    def test_validation_flags_preserve_pass_and_fail_without_polluting_dimensions(self):
        metrics = self.metrics(LOW_LATENCY.replace('Combine=PASSED', 'Combine=FAILED'))
        self.assertEqual(metrics['validation.dispatch.passed']['value'], 1)
        self.assertEqual(metrics['validation.combine.passed']['value'], 0)
        self.assertEqual(metrics['validation.combine.passed']['unit'], '1')
        self.assertFalse(any(key.startswith('validation_')
                             for row in metrics.values() for key in row['dimensions']))

    def test_dispatch_only_and_no_cupti_do_not_invent_measurements(self):
        log = LOW_LATENCY.split('Combine:')[0] + (
            '\n--- Kernel-only performance ---\n  NOTE: CUPTI support was not compiled.\n'
            'Global validation: Dispatch=PASSED\n'
        )
        metrics = self.metrics(log)
        self.assertIn('host.dispatch.latency.avg', metrics)
        self.assertIn('validation.dispatch.passed', metrics)
        self.assertFalse(any('combine' in key or key.startswith('kernel.') for key in metrics))

    def test_backward_pass_is_distinct_from_forward_measurements(self):
        summary = HIGH_THROUGHPUT.split('=== Summary', 1)[1].split('--- UpdateHandle timing ---')[0]
        log = HIGH_THROUGHPUT + (
            '\n================= BACKWARD PASS (High Throughput) =================\n'
            '=== Summary' + summary + '\nGlobal backward validation: PASSED\n'
        )
        metrics = self.metrics(log)
        self.assertEqual(metrics['backward.host.dispatch.latency.avg']['value'], 82.25)
        self.assertEqual(metrics['host.dispatch.latency.avg']['value'], 82.25)
        self.assertEqual(metrics['validation.backward.passed']['value'], 1)

    def test_malformed_and_nonfinite_measurements_are_errors(self):
        for bad in ('avg=nan us', 'avg=inf us', 'avg=-inf us', 'avg=not_a_number us',
                    'avg=61.41 us, min=broken'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                observations_from_log(LOW_LATENCY.replace('avg=61.41 us', bad))
        current = (HERE / 'fixtures/current_high_throughput.log').read_text()
        with self.assertRaisesRegex(ValueError, 'Malformed effective'):
            observations_from_log(current.replace('nvl_send=20.00 MB (70 tokens), ', ''))

    def test_invalid_dimension_and_oversized_output_fail_before_writing_json(self):
        for log, limit in ((LOW_LATENCY.replace('bf16', 'bf16\0bad'), 10 * 1024 * 1024),
                           (LOW_LATENCY, 1)):
            stdout, stderr = io.StringIO(), io.StringIO()
            stdin = io.TextIOWrapper(io.BytesIO(log.encode()))
            with mock.patch.object(parse_ep_bench.sys, 'stdin', stdin), \
                    mock.patch.object(parse_ep_bench, 'MAX_OUTPUT_BYTES', limit), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                status = parse_ep_bench.main()
            self.assertEqual(status, 1)
            self.assertEqual(stdout.getvalue(), '')
            self.assertIn('EP metrics parser:', stderr.getvalue())

    def run_parser(self, log):
        return subprocess.run(
            [sys.executable, '-I', str(HERE / 'parse_ep_bench.py')],
            input=log, capture_output=True, timeout=10,
        )

    def test_command_emits_v1_json_without_nvsubmit_or_site_packages(self):
        result = self.run_parser(LOW_LATENCY.encode())
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(set(output), {'schema_version', 'family', 'observations'})
        self.assertEqual(output['schema_version'], 1)
        self.assertEqual(output['family'], 'ep_bench')
        self.assertEqual(output['observations'], observations_from_log(LOW_LATENCY))
        self.assertEqual(result.stderr, b'')
        seen = set()
        for row in output['observations']:
            self.assertEqual(set(row), {'name', 'value', 'unit', 'dimensions'})
            self.assertIsInstance(row['name'], str)
            self.assertTrue(row['name'].strip())
            self.assertIsInstance(row['unit'], str)
            self.assertTrue(row['unit'].strip())
            self.assertNotIsInstance(row['value'], bool)
            self.assertTrue(math.isfinite(row['value']))
            self.assertIsInstance(row['dimensions'], dict)
            for key, value in row['dimensions'].items():
                self.assertTrue(key.strip())
                self.assertIsInstance(value, (str, bool, int, float))
                if isinstance(value, (int, float)):
                    self.assertTrue(math.isfinite(value))
            identity = (row['name'], row['unit'], json.dumps(row['dimensions'], sort_keys=True))
            self.assertNotIn(identity, seen)
            seen.add(identity)


    def test_command_fails_with_diagnostic_and_no_partial_json(self):
        for log in (b'no benchmark', b'\xff', LOW_LATENCY.replace('avg=61.41 us', 'avg=1e999 us').encode()):
            with self.subTest(log=log[:20]):
                result = self.run_parser(log)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b'')
                self.assertIn(b'EP metrics parser:', result.stderr)


if __name__ == '__main__':
    unittest.main()

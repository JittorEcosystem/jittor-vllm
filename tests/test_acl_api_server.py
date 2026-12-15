"""Pure Host/source controls. No fake vLLM modules, Runtime or tensor objects."""
import asyncio
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest

from jittor_vllm import acl_api_server as api


def host_callback():
    return "real Host source control"


def host_default(value=3):
    return value


class ApiServerHostContracts(unittest.TestCase):
    def test_non_target_does_not_touch_module(self):
        previous = os.environ.pop(api.FLAG, None)
        try:
            self.assertFalse(api.guard_launcher(object()))
        finally:
            if previous is not None:
                os.environ[api.FLAG] = previous

    def test_actual_callable_and_changed_live_code(self):
        path = Path(__file__).resolve()
        source = (path.read_bytes(), path)
        module = sys.modules[__name__]
        self.assertIs(api._function(module, "host_callback", source), host_callback)
        changed = compile('def host_callback():\n return "changed"\n', str(path), 'exec')
        code = next(c for c in changed.co_consts if hasattr(c, 'co_name'))
        function = FunctionType(code, globals(), 'host_callback')
        function.__qualname__ = 'host_callback'
        with self.assertRaisesRegex(RuntimeError, 'callable owner'):
            api._function(module, 'host_callback', source, function)

    def test_changed_defaults_rejected_with_original_code(self):
        path = Path(__file__).resolve()
        source = (path.read_bytes(), path)
        module = sys.modules[__name__]
        self.assertIs(api._function(module, 'host_default', source), host_default)
        changed = FunctionType(host_default.__code__, globals(), 'host_default', (4,))
        changed.__qualname__ = 'host_default'
        with self.assertRaisesRegex(RuntimeError, 'defaults changed'):
            api._function(module, 'host_default', source, changed)

    def test_normal_cleanup_order_and_result(self):
        events = []
        async def operation():
            events.append('original HTTP shutdown awaitable')
            return 17
        async def cleanup():
            events.append('original client cleanup')
        self.assertEqual(asyncio.run(api._cleanup_after(operation(), cleanup)), 17)
        self.assertEqual(events, ['original HTTP shutdown awaitable', 'original client cleanup'])

    def test_operation_failure_cleanup_and_exact_error(self):
        failure = LookupError('original failure')
        events = []
        async def operation():
            raise failure
        async def cleanup():
            events.append('cleanup')
        with self.assertRaises(LookupError) as caught:
            asyncio.run(api._cleanup_after(operation(), cleanup))
        self.assertIs(caught.exception, failure)
        self.assertEqual(events, ['cleanup'])

    def test_double_failure_retains_original_with_cleanup_cause(self):
        original, cleanup_error = LookupError('original'), ValueError('cleanup')
        async def operation():
            raise original
        async def cleanup():
            raise cleanup_error
        with self.assertRaises(LookupError) as caught:
            asyncio.run(api._cleanup_after(operation(), cleanup))
        self.assertIs(caught.exception, original)
        self.assertIs(caught.exception.__cause__, cleanup_error)

    def test_cancellation_still_cleans(self):
        events = []
        async def operation():
            raise asyncio.CancelledError()
        async def cleanup():
            events.append('cleanup')
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(api._cleanup_after(operation(), cleanup))
        self.assertEqual(events, ['cleanup'])

    def test_successful_operation_cleanup_failure_propagates(self):
        async def operation():
            return 1
        async def cleanup():
            raise ValueError('cleanup')
        with self.assertRaisesRegex(ValueError, 'cleanup'):
            asyncio.run(api._cleanup_after(operation(), cleanup))

    def test_real_official_source_and_provider_refusals(self):
        upstream = os.environ.get('JITTOR_VLLM_TEST_UPSTREAM_ROOT')
        site = os.environ.get('JITTOR_VLLM_TEST_VLLM_SITE')
        if not upstream or not site:
            self.skipTest('Supply actual existing original source and installed vLLM site')
        server = Path(upstream) / 'examples/applications/api_server/server.py'
        client = server.with_name('client.py')
        self.assertEqual(hashlib.sha256(client.read_bytes()).hexdigest(), api.CLIENT_SHA256)
        self.assertTrue(api.is_example(['example', str(server), '--']))
        self.assertFalse(api.is_example(['example', str(client), '--']))
        api.verify_sources(site)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            copy = root / 'server.py'
            copy.write_bytes(server.read_bytes() + b'\n# Host changed-source control\n')
            self.assertFalse(api.is_example(['example', str(copy), '--']))
            for relative in api.SOURCES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((Path(site) / relative).read_bytes())
            api.verify_sources(root)
            for relative in api.SOURCES:
                path = root / relative
                original = path.read_bytes()
                path.write_bytes(original + b'\n# changed\n')
                with self.assertRaisesRegex(RuntimeError, 'provider changed'):
                    api.verify_sources(root)
                path.write_bytes(original)
            escaped = root / next(iter(api.SOURCES))
            escaped.unlink()
            escaped.symlink_to(Path(site) / next(iter(api.SOURCES)))
            with self.assertRaisesRegex(RuntimeError, 'provider changed'):
                api.verify_sources(root)


if __name__ == '__main__':
    unittest.main()

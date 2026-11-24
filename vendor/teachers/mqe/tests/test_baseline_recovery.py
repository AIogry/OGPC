"""Independent recovery safety regressions; no GPU, campaign, or app is changed."""
import importlib.util
from pathlib import Path
import stat
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('recovery_runner', ROOT / 'scripts/run_baselines.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

SESSION = '/opt/todesk/bin/ToDesk_Session'


class RecoverySafetyTests(unittest.TestCase):
    def check_root_fallback(self, pid='100', status='Uid:\t0\t0\t0\t0\n', argv0=SESSION,
                            resolution_error=None, reported_path=SESSION):
        if resolution_error is None:
            resolution_error = PermissionError('proc exe is protected')
        with mock.patch.object(runner, 'trusted_gpu_executables', return_value=(SESSION,)), \
             mock.patch.object(Path, 'resolve', autospec=True, side_effect=resolution_error), \
             mock.patch.object(Path, 'read_text', autospec=True, return_value=status), \
             mock.patch.object(Path, 'read_bytes', autospec=True, return_value=argv0.encode() + b'\0--session\0'):
            return runner.gpu_process_is_allowed(pid, reported_path, (SESSION,))

    def test_restarted_root_session_is_verified_with_its_new_pid(self):
        self.assertTrue(self.check_root_fallback(pid='100'))
        self.assertTrue(self.check_root_fallback(pid='200'))

    def test_fallback_requires_every_uid_to_be_root_and_exact_argv0(self):
        for status in ('Uid:\t1000\t1000\t1000\t1000\n', 'Uid:\t0\t1000\t0\t0\n',
                       'Uid:\t0\t0\t0\n', 'Name:\tToDesk_Session\n',
                       'Uid:\t0\t0\t0\t0\nUid:\t0\t0\t0\t0\n'):
            with self.subTest(status=status):
                self.assertFalse(self.check_root_fallback(status=status))
        for argv0 in ('ToDesk_Session', '/tmp/ToDesk_Session', SESSION + '-copy', '/usr/bin/python'):
            with self.subTest(argv0=argv0):
                self.assertFalse(self.check_root_fallback(argv0=argv0))

    def test_fallback_is_not_used_for_missing_or_other_proc_errors(self):
        for error in (FileNotFoundError('gone'), ProcessLookupError('gone'), OSError('unreadable')):
            with self.subTest(error=type(error).__name__):
                self.assertFalse(self.check_root_fallback(resolution_error=error))
        for pid in ('0', '-1', '../100', 'unknown'):
            with self.subTest(pid=pid):
                self.assertFalse(self.check_root_fallback(pid=pid))

    def test_process_name_or_actual_executable_mismatch_is_rejected(self):
        self.assertFalse(self.check_root_fallback(reported_path='/tmp/ToDesk_Session'))
        with mock.patch.object(runner, 'trusted_gpu_executables', return_value=(SESSION,)), \
             mock.patch.object(Path, 'resolve', autospec=True, return_value=Path('/usr/bin/python')):
            self.assertFalse(runner.gpu_process_is_allowed('100', SESSION, (SESSION,)))
        self.assertFalse(runner.gpu_process_is_allowed('100', SESSION, ()))

    def test_root_owned_executable_validation_rejects_writable_or_untrusted_files(self):
        for uid, mode, expected in ((0, stat.S_IFREG | 0o755, True),
                                    (1000, stat.S_IFREG | 0o755, False),
                                    (0, stat.S_IFREG | 0o775, False),
                                    (0, stat.S_IFREG | 0o757, False),
                                    (0, stat.S_IFREG | 0o644, False),
                                    (0, stat.S_IFDIR | 0o755, False)):
            with self.subTest(uid=uid, mode=oct(mode)), \
                 mock.patch.object(Path, 'resolve', autospec=True, return_value=Path(SESSION)), \
                 mock.patch.object(Path, 'stat', autospec=True, return_value=SimpleNamespace(st_uid=uid, st_mode=mode)):
                if expected:
                    self.assertEqual(runner.trusted_gpu_executables([SESSION]), (SESSION,))
                else:
                    with self.assertRaises(ValueError):
                        runner.trusted_gpu_executables([SESSION])

    def test_allowing_todesk_does_not_allow_an_unknown_gpu_process(self):
        gpu = '0, GPU-zero, NVIDIA\n'
        processes = f'GPU-zero, 100, {SESSION}\nGPU-zero, 200, /usr/bin/python\n'
        with mock.patch.object(runner.subprocess, 'check_output', side_effect=[gpu, processes]), \
             mock.patch.object(runner, 'gpu_process_is_allowed', side_effect=lambda pid, path, _: path == SESSION), \
             mock.patch.object(runner, 'process_has_exited', return_value=False):
            with self.assertRaisesRegex(ValueError, '/usr/bin/python'):
                runner.check_gpu_occupancy(['0'], allowed_executables=(SESSION,))

    def test_unreadable_process_directory_is_not_treated_as_exited(self):
        with mock.patch.object(Path, 'stat', autospec=True, side_effect=PermissionError('protected')):
            self.assertFalse(runner.process_has_exited('100'))
        with mock.patch.object(Path, 'stat', autospec=True, side_effect=FileNotFoundError('gone')):
            self.assertTrue(runner.process_has_exited('100'))


if __name__ == '__main__':
    unittest.main()

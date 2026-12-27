import unittest
from unittest.mock import MagicMock, patch

from utils.processes import submit_job


class TestProcessesUtils(unittest.TestCase):
    def test_submit_job_waits_for_process_when_streaming_raises(self):
        class FailingStdout:
            def __iter__(self):
                raise RuntimeError("stream read error")

            def close(self):
                pass

        mock_proc = MagicMock()
        mock_proc.stdout = FailingStdout()
        mock_proc.returncode = 0

        with patch("utils.processes.subprocess.Popen", return_value=mock_proc):
            with self.assertRaises(RuntimeError):
                submit_job(["echo", "hello"])

        mock_proc.wait.assert_called_once()

    def test_submit_job_accepts_string_command_with_args(self):
        mock_proc = MagicMock()
        mock_proc.stdout = []
        mock_proc.returncode = 0

        with (
            patch("utils.processes.os.name", "posix"),
            patch("utils.processes.subprocess.Popen", return_value=mock_proc) as mock_popen,
        ):
            rc = submit_job("python -c 'print(1)'")

        self.assertEqual(rc, 0)
        self.assertEqual(mock_popen.call_args[0][0], ["python", "-c", "print(1)"])

    def test_submit_job_windows_passes_string_command_directly_to_popen(self):
        for cmd in (
            '"C:\\Program Files\\app.exe" --msg "hello world"',
            'app.exe --msg="hello world"',
            'app.exe --msg "hello \\"world\\""',
        ):
            with self.subTest(cmd=cmd):
                mock_proc = MagicMock()
                mock_proc.stdout = []
                mock_proc.returncode = 0

                with (
                    patch("utils.processes.os.name", "nt"),
                    patch("utils.processes.subprocess.Popen", return_value=mock_proc) as mock_popen,
                ):
                    submit_job(cmd)

                self.assertEqual(mock_popen.call_args[0][0], cmd)


if __name__ == "__main__":
    unittest.main()

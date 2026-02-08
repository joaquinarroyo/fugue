"""CUDA MPS (Multi-Process Service) management."""

import os
import shutil
import subprocess
import time
from pathlib import Path


# nvidia-cuda-mps-server may live in /usr/sbin which is not always in PATH
_MPS_SBIN = "/usr/sbin"


class MPSManager:
    """Manages CUDA MPS daemon lifecycle."""

    PIPE_DIR = "/tmp/mps_pipe"
    LOG_DIR = "/tmp/mps_log"

    @staticmethod
    def _ensure_path() -> None:
        """Make sure /usr/sbin is in PATH so the control daemon can find nvidia-cuda-mps-server."""
        path = os.environ.get("PATH", "")
        if _MPS_SBIN not in path.split(os.pathsep):
            os.environ["PATH"] = f"{_MPS_SBIN}{os.pathsep}{path}"

    @staticmethod
    def is_running() -> bool:
        """Check if MPS control daemon is currently running."""
        try:
            result = subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps-control"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def start(gpu_index: int = 0, timeout: float = 10.0) -> bool:
        """
        Start MPS daemon if not already running.

        Steps:
        1. Ensure /usr/sbin is in PATH (nvidia-cuda-mps-server lives there).
        2. Set CUDA_VISIBLE_DEVICES so the daemon targets the right GPU.
        3. Clean up stale pipe/log directories.
        4. Launch the daemon and wait until it is ready.

        Returns True if started successfully or already running.
        """
        MPSManager._ensure_path()

        # If a daemon is already running, try to stop it first for a clean start
        if MPSManager.is_running():
            MPSManager.stop()
            time.sleep(1)

        try:
            # Clean stale sockets / logs
            for d in (MPSManager.PIPE_DIR, MPSManager.LOG_DIR):
                if os.path.exists(d):
                    shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)

            # Required environment for daemon AND future child processes
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPSManager.PIPE_DIR
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = MPSManager.LOG_DIR

            # Start daemon
            subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            # Wait until the control socket appears (daemon is ready to accept)
            deadline = time.time() + timeout
            control_sock = os.path.join(MPSManager.PIPE_DIR, "control")
            while time.time() < deadline:
                if os.path.exists(control_sock):
                    break
                time.sleep(0.2)
            else:
                print("Warning: MPS control socket did not appear in time")
                return False

            # Small extra wait for the daemon to be fully ready
            time.sleep(1)

            print("MPS started successfully")
            return True

        except Exception as e:
            print(f"Failed to start MPS: {e}")
            return False

    @staticmethod
    def stop() -> bool:
        """
        Stop MPS daemon if running.
        Returns True if stopped successfully or not running.
        """
        if not MPSManager.is_running():
            return True

        try:
            env = os.environ.copy()
            env.setdefault("CUDA_MPS_PIPE_DIRECTORY", MPSManager.PIPE_DIR)
            subprocess.run(
                ["sh", "-c", "echo quit | nvidia-cuda-mps-control"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=10,
            )
            # Wait for daemon to exit
            for _ in range(20):
                if not MPSManager.is_running():
                    break
                time.sleep(0.5)
            print("MPS stopped successfully")
            return True

        except Exception as e:
            # Force kill as last resort
            try:
                subprocess.run(
                    ["sh", "-c", "pkill -f nvidia-cuda-mps"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
            print(f"Failed to stop MPS gracefully: {e}")
            return False

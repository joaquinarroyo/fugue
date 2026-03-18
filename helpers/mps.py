"""CUDA MPS (Multi-Process Service) management."""

import os
import shutil
import subprocess
import time

# nvidia-cuda-mps-server may live in /usr/sbin which is not always in PATH
_MPS_SBIN = "/usr/sbin"


class MPSManager:
    """
    Manages CUDA MPS daemon lifecycle.
    """

    PIPE_DIR = "/tmp/mps_pipe"
    LOG_DIR = "/tmp/mps_log"

    @staticmethod
    def _ensure_path() -> None:
        """
        Make sure /usr/sbin is in PATH so the control daemon can find nvidia-cuda-mps-server.
        """
        path = os.environ.get("PATH", "")
        if _MPS_SBIN not in path.split(os.pathsep):
            os.environ["PATH"] = f"{_MPS_SBIN}{os.pathsep}{path}"

    @staticmethod
    def is_running() -> bool:
        """
        Check if MPS control daemon is currently running.

        Returns:
            True if MPS daemon is running, False otherwise
        """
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
    def start(
        gpu_index: int = 0, timeout: float = 10.0, force_restart: bool = False
    ) -> bool:
        """
        Start MPS daemon if not already running. Ensures /usr/sbin is in PATH, sets CUDA_VISIBLE_DEVICES, cleans up stale directories, and launches the daemon.

        Args:
            gpu_index: CUDA device index to target
            timeout: Maximum time in seconds to wait for daemon to be ready
            force_restart: If False (default), skip restart when daemon and control socket are both healthy

        Returns:
            True if started successfully or already running, False otherwise
        """
        MPSManager._ensure_path()

        control_sock = os.path.join(MPSManager.PIPE_DIR, "control")
        daemon_healthy = MPSManager.is_running() and os.path.exists(control_sock)
        if daemon_healthy and not force_restart:
            return True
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

        Returns:
            True if stopped successfully or not running, False otherwise
        """
        if not MPSManager.is_running():
            return True

        MPSManager._ensure_path()
        env = os.environ.copy()
        env.setdefault("CUDA_MPS_PIPE_DIRECTORY", MPSManager.PIPE_DIR)

        # Terminate the server process first so it stops accepting connections;
        # then the control daemon can exit cleanly without waiting on active clients.
        try:
            subprocess.run(
                ["pkill", "-TERM", "-f", "nvidia-cuda-mps-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.5)
        except Exception:
            pass

        # Send quit command; TimeoutExpired is not fatal — the daemon may still exit
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input=b"quit\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            pass  # quit was sent; daemon is slow to acknowledge
        except Exception as e:
            print(f"MPS quit command failed: {e}")

        # Wait up to 10 s for the daemon to exit
        for _ in range(20):
            if not MPSManager.is_running():
                print("MPS stopped successfully")
                return True
            time.sleep(0.5)

        # Force kill as last resort
        print("MPS did not stop gracefully, force-killing")
        try:
            subprocess.run(
                ["pkill", "-f", "nvidia-cuda-mps"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

        time.sleep(1)
        return not MPSManager.is_running()

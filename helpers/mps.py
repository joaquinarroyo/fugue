"""CUDA MPS (Multi-Process Service) management."""

import os
import subprocess
from pathlib import Path


class MPSManager:
    """Manages CUDA MPS daemon lifecycle."""

    PIPE_DIR = "/tmp/mps_pipe"
    LOG_DIR = "/tmp/mps_log"

    @staticmethod
    def is_running() -> bool:
        """Check if MPS is currently running."""
        try:
            result = subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def start() -> bool:
        """
        Start MPS daemon if not already running.
        Returns True if started successfully or already running.
        """
        if MPSManager.is_running():
            print("MPS already running")
            return True

        try:
            # Setup directories
            os.makedirs(MPSManager.PIPE_DIR, exist_ok=True)
            os.makedirs(MPSManager.LOG_DIR, exist_ok=True)

            # Set environment variables
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPSManager.PIPE_DIR
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = MPSManager.LOG_DIR

            # Stop any previous daemon (cleanup)
            subprocess.run(
                ["sh", "-c", "echo quit | nvidia-cuda-mps-control"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Start daemon
            subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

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
            print("MPS not running")
            return True

        try:
            subprocess.run(
                ["sh", "-c", "echo quit | nvidia-cuda-mps-control"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            print("MPS stopped successfully")
            return True

        except Exception as e:
            print(f"Failed to stop MPS: {e}")
            return False

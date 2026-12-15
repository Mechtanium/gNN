"""The pre-jax bootstrap: the driver-visibility guard that turns "Backend 'cuda'
is not in the list of known backends" into a diagnosis, or fixes it."""
import ctypes.util
import os
import shutil
from pathlib import Path

import pytest

from modules import bootstrap


def test_driver_already_on_the_loader_path_needs_no_preload(monkeypatch):
    # libm is always findable: the guard is a no-op and touches nothing.
    monkeypatch.setattr(bootstrap, "_DRIVER_SONAME", "libm.so.6")
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    assert bootstrap.ensure_driver_visible() is None
    assert os.environ["LD_LIBRARY_PATH"] == ""


def test_driver_mounted_off_the_loader_path_is_preloaded(tmp_path, monkeypatch):
    """GKE's situation: the library exists under /usr/local/nvidia/lib64 (here a
    temp dir) but the loader cannot find it by name."""
    real = ctypes.util.find_library("m")
    src = Path(f"/lib/x86_64-linux-gnu/{real}") if real and not real.startswith("/") else Path(real or "")
    if not src.is_file():
        pytest.skip("no libm to stand in for the driver")
    soname = "libperdtest-driver.so.1"
    mount = tmp_path / "nvidia" / "lib64"
    mount.mkdir(parents=True)
    shutil.copy(src, mount / soname)
    monkeypatch.setattr(bootstrap, "_DRIVER_SONAME", soname)
    monkeypatch.setattr(bootstrap, "_DRIVER_DIRS", (str(mount),))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/other/lib")
    assert bootstrap.ensure_driver_visible() == str(mount / soname)
    assert os.environ["LD_LIBRARY_PATH"] == f"{mount}:/opt/other/lib"


def test_missing_driver_is_diagnosed_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "_DRIVER_SONAME", "libperdtest-absent.so.1")
    monkeypatch.setattr(bootstrap, "_DRIVER_DIRS", (str(tmp_path),))
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    with pytest.raises(RuntimeError) as exc:
        bootstrap.ensure_driver_visible()
    assert "LD_LIBRARY_PATH" in str(exc.value) and "JAX_PLATFORMS=cpu" in str(exc.value)


# ------------------------------------------------------------ a CPU workstation (medium class)
def _cgroup(tmp_path, path: str, files: dict[str, str]) -> tuple[Path, Path]:
    """A fake cgroup v2 mount with ``cpu.max`` files at the given groups, and the
    ``/proc/self/cgroup`` that places the process at ``path``."""
    root = tmp_path / "cgroup"
    for group, text in files.items():
        (root / group).mkdir(parents=True, exist_ok=True)
        (root / group / "cpu.max").write_text(text)
    proc = tmp_path / "proc_cgroup"
    proc.write_text(f"0::{path}\n")
    return root, proc


def test_a_pods_quota_is_read_from_its_own_group(tmp_path):
    """A container with its own cgroup namespace sees itself at the mount root."""
    root, proc = _cgroup(tmp_path, "/", {".": "400000 100000\n"})
    assert bootstrap.cpu_quota(root, proc) == 4.0


def test_the_tightest_quota_along_the_path_wins(tmp_path):
    root, proc = _cgroup(tmp_path, "/kubepods/pod1/worker",
                         {"kubepods": "max 100000", "kubepods/pod1": "250000 100000",
                          "kubepods/pod1/worker": "800000 100000"})
    assert bootstrap.cpu_quota(root, proc) == 2.5


def test_no_quota_means_unlimited(tmp_path):
    root, proc = _cgroup(tmp_path, "/user.slice", {"user.slice": "max 100000"})
    assert bootstrap.cpu_quota(root, proc) is None
    assert bootstrap.cpu_quota(root, tmp_path / "absent") is None
    v1 = tmp_path / "v1"
    v1.write_text("4:cpu,cpuacct:/docker/abc\n")
    assert bootstrap.cpu_quota(root, v1) is None


def test_the_budget_is_the_affinity_cut_to_the_quota(monkeypatch):
    cpus = set(range(8))
    monkeypatch.setattr(bootstrap.os, "sched_getaffinity", lambda pid: cpus)
    for quota, budget in ((None, 8), (4.0, 4), (2.5, 3), (0.5, 1), (16.0, 8)):
        monkeypatch.setattr(bootstrap, "cpu_quota", lambda q=quota: q)
        assert bootstrap.cpu_budget() == budget


def test_a_cpu_host_trains_on_one_device(monkeypatch):
    """No XLA flag splits the CPU into devices, because these would share the host's memory
    while all of them built the whole point-wise Gramian block."""
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.setattr(bootstrap, "installed_accelerators", lambda: [])
    assert bootstrap.platforms_for_host() == "cpu"
    assert os.environ["XLA_FLAGS"] == ""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert bootstrap.platforms_for_host() == "cpu"


def test_the_cpu_backend_leaves_no_thread_pinned():
    """The pools are sized under a narrowed mask, then all narrowed threads get the whole
    mask back, the calling thread included."""
    full = os.sched_getaffinity(0)
    if len(full) < 2:
        pytest.skip("needs two CPUs to narrow the mask")
    assert bootstrap.init_cpu_backend(1) == 1
    assert os.sched_getaffinity(0) == full
    for task in Path("/proc/self/task").iterdir():
        try:
            assert os.sched_getaffinity(int(task.name)) != {min(full)}
        except OSError:
            continue

"""Colab jobs through the real CLI, against a fake `colab` command. The fake runs the real launcher locally,
so the generated code, the finish marker and the result archive are exercised. No account or network is touched."""
import json, os, subprocess, sys, time, unittest, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_runner import Base, write
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_backend import LAUNCHER

FAKE_COLAB = r'''
import json, os, pathlib, shutil, subprocess, sys
D = pathlib.Path(os.environ["FAKE_DIR"]) / "colab"; D.mkdir(exist_ok=True); a = sys.argv[1:]
flag = lambda n: (D.parent / n).exists()
name = a[a.index("-s") + 1]; vm = D / name
with open(D.parent / "colab.txt", "a") as f: f.write(" ".join(a[:1] + a[3:] if a[0] == "new" else a[:1]) + "\n")
# Windows cannot replace a file while another process reads it; Colab's Linux can. Only the fake needs this.
RETRY = """
import os, time
_replace = os.replace
def replace(a, b):
    for _ in range(200):
        try: return _replace(a, b)
        except PermissionError: time.sleep(0.01)
    _replace(a, b)
os.replace = replace
"""
def fail(text): print(text); sys.exit(1)
if flag("offline"): fail("[colab] Error: Connection error")
if flag("signedout"): print("To authorize colab-cli, visit this URL in any browser:\nEnter the authorization code: \nAborted."); sys.exit(0)
local = lambda p: vm / p.removeprefix("content/")
if a[0] == "new":
    if flag("full"): fail("[colab] Allocation refused (precondition failed).")
    vm.mkdir()                                              # fails if a VM with this name was left behind
    if flag("crash"): (D.parent / "crash").unlink(); os.kill(os.getppid(), 9)
    print("[colab] Session READY.")
elif a[0] == "stop":
    if flag("nostop"): fail("[colab] Error: 500")
    if not vm.exists(): fail(f"[colab] Session '{name}' not found.")
    shutil.rmtree(vm, ignore_errors=True)
elif flag("gone") or not vm.exists(): fail(f"[colab] Session '{name}' not found.")
elif a[0] == "upload": shutil.copy(a[3], local(a[4]))
elif a[0] == "download":
    if not local(a[3]).exists(): fail(f"[colab] Download failed: File or directory not found: {a[3]}")
    shutil.copy(local(a[3]), a[4])
elif a[0] == "exec":
    if flag("noexec"): fail("Kernel dead before the code finished.")
    code = pathlib.Path(a[a.index("-f") + 1]).read_text().replace("/content", vm.as_posix())
    sys.exit(subprocess.run([sys.executable, "-"], input=(RETRY + code).encode()).returncode)
'''


class ColabTest(Base):
    def setUp(self):
        super().setUp()
        write(self.tmp / "fake_colab.py", FAKE_COLAB)
        self.env["COLAB_CLI"] = str(self.tmp / "fake_colab.py")
        self.addCleanup(self.let_jobs_end)

    def let_jobs_end(self):
        """Also runs after every test, so that no job is left running in the background."""
        (self.fake / "hold").unlink(missing_ok=True)
        for _ in range(100):
            if not any('"running"' in p.read_text() for p in (self.fake / "colab").glob("*/kr_status.json")):
                return
            time.sleep(0.05)

    def on_colab(self, method, *extra, **kw):
        return self.queue(method, "t", "--on", "colab", *extra, **kw)

    def vms(self):
        return sorted(p.name for p in (self.fake / "colab").glob("*"))

    def calls(self, name):
        p = self.fake / "colab.txt"
        return [l for l in (p.read_text().splitlines() if p.exists() else []) if l.split()[0] == name]

    def state(self):
        return json.loads((self.home / "runs/t/state.json").read_text(encoding="utf-8"))

    def slow_job(self):
        """A job that runs as long as the file 'hold' exists."""
        write(self.fake / "hold", "")
        write(self.home / "projects/demo/run_job.py", "import pathlib, time\ndef run(job, root, out):\n"
              f"    while pathlib.Path({str(self.fake / 'hold')!r}).exists(): time.sleep(0.05)\n"
              "    return {'score': 7}\n")

    def until(self, status, method="c"):
        for _ in range(60):
            self.tick()
            if self.states()[method] == status:
                return
            time.sleep(0.1)
        log = (self.home / f"runs/t/{method}/package/colab.log").read_text(errors="replace")
        self.fail(f"{method} never became {status}: {self.state()}\n{log}")

    def test_dry_run_starts_nothing(self):
        out = self.on_colab("c", yes=False)
        self.assertIn("Colab", out)
        self.assertIn("Nothing was queued", out)
        self.assertFalse((self.home / "runs").exists())
        self.assertEqual(self.calls("new"), [])

    def test_kaggle_and_colab_side_by_side(self):
        self.config(max_parallel=1)
        write(self.fake / "instant", "")
        self.queue("k")
        self.on_colab("c")
        self.run_cli("watch", "--interval", "0")
        self.assertEqual(self.states(), {"k": "complete", "c": "complete"})
        self.assertEqual(self.pushes(), ["kr-t-k"])
        out = self.home / "runs/t/c/output"
        self.assertEqual(json.loads((out / "metrics.json").read_text())["score"], 1)
        self.assertIn("DONE", (out / "kr-t-c.log").read_text())
        self.assertEqual(self.vms(), [])
        table = self.run_cli("compare", "--task", "t")
        self.assertIn("| c |", table)
        self.assertIn("| k |", table)

    def test_limits_are_separate(self):
        self.config(max_parallel=2)                          # Colab keeps its own default of 1: the two limits differ
        self.slow_job()
        for m in ("c", "d"):
            self.on_colab(m)
        for m in ("k", "l", "n"):
            self.queue(m)
        self.tick()
        self.assertEqual(self.states(), {"c": "queued", "d": "waiting", "k": "queued", "l": "queued", "n": "waiting"})

    def test_gpu_only_on_request(self):
        self.config(colab_gpu="L4")
        self.on_colab("c")
        self.until("complete")
        write(self.home / "job.json", {"x": 1, "gpu": True})
        self.on_colab("g")
        self.until("complete", "g")
        self.assertEqual(self.calls("new"), ["new", "new --gpu L4"])

    def test_failed_job_brings_its_error_and_frees_the_vm(self):
        write(self.home / "projects/demo/run_job.py", "def run(job, root, out): raise ValueError('boom')\n")
        self.on_colab("c")
        self.until("error")
        self.assertIn("boom", (self.home / "runs/t/c/output/error.json").read_text())
        self.assertEqual(self.vms(), [])

    def test_lost_vm_is_an_error_and_is_not_resent(self):
        self.slow_job()
        self.on_colab("c")
        self.tick()
        write(self.fake / "gone", "")
        self.tick(); self.tick()
        self.assertEqual(self.states(), {"c": "error"})
        self.assertIn("Colab", self.state()["methods"]["c"]["last_error"])
        self.assertEqual(len(self.calls("new")), 1)

    def test_offline_changes_nothing(self):
        self.slow_job()
        self.on_colab("c")
        self.tick()
        write(self.fake / "offline", "")
        self.assertIn("unknown", self.tick())
        self.assertEqual(self.states(), {"c": "queued"})
        (self.fake / "offline").unlink()
        self.let_jobs_end()
        self.until("complete")

    def test_watch_can_stop_while_the_job_runs(self):
        self.slow_job()
        self.on_colab("c")
        self.tick()                                          # this process ends; the job must go on without it
        self.assertEqual(self.states(), {"c": "queued"})
        self.tick()
        self.assertEqual(self.states(), {"c": "running"})
        self.let_jobs_end()
        self.run_cli("watch", "--interval", "0")
        self.assertEqual(self.states(), {"c": "complete"})
        self.assertEqual(len(self.calls("new")), 1)

    def test_interrupted_send_starts_over_with_one_vm(self):
        self.on_colab("c")
        write(self.fake / "crash", "")
        self.env["GITHUB_ACTIONS"] = "true"
        self.run_cli("tick", ok=False)
        self.assertEqual(self.states(), {"c": "sending"})
        self.until("complete")
        self.assertEqual(len(self.calls("new")), 2)
        self.assertEqual(self.vms(), [])

    def test_no_capacity_waits_before_asking_again(self):
        self.on_colab("c")
        write(self.fake / "full", "")
        self.tick(); self.tick()
        self.assertEqual(self.states(), {"c": "waiting"})
        self.assertEqual(len(self.calls("new")), 1)
        (self.fake / "full").unlink()
        st = self.state()
        st["methods"]["c"]["not_before"] = 0
        write(self.home / "runs/t/state.json", st)
        self.until("complete")

    def test_network_error_is_retried_in_the_next_round(self):
        self.on_colab("c")
        write(self.fake / "offline", "")
        self.tick()
        self.assertEqual(self.states(), {"c": "waiting"})
        (self.fake / "offline").unlink()
        self.until("complete")                               # no 10 minute wait: only a refused machine waits

    def test_vm_is_stopped_when_the_job_cannot_start(self):
        self.on_colab("c")
        write(self.fake / "noexec", "")
        self.tick()
        self.assertEqual(self.states(), {"c": "waiting"})
        self.assertEqual(self.vms(), [])

    def test_failed_stop_is_retried(self):
        self.slow_job()
        self.on_colab("c")
        self.tick()
        write(self.fake / "nostop", "")
        self.let_jobs_end()
        self.until("complete")
        self.assertEqual(self.vms(), ["kr-t-c"])
        self.assertIn("left=1", self.tick())                 # watch must not end while a VM is still on
        (self.fake / "nostop").unlink()
        self.assertIn("left=0", self.tick())
        self.assertEqual(self.vms(), [])

    def test_only_small_and_requested_files_come_back(self):
        write(self.home / "projects/demo/project.json", {"kernel_prefix": "kr", "outputs": ["lora/*"]})
        write(self.home / "projects/demo/run_job.py", "def run(job, root, out):\n    (out / 'lora').mkdir()\n"
              "    (out / 'lora/a.bin').write_text('x'); (out / 'ckpt.bin').write_text('x')\n    return {'score': 1}\n")
        self.assertIn("deleted", self.on_colab("c"))
        self.until("complete")
        out = self.home / "runs/t/c/output"
        self.assertTrue((out / "lora/a.bin").exists())
        self.assertFalse((out / "ckpt.bin").exists())

    def test_running_job_writes_small_files_to_a_partial_zip(self):
        self.config(colab_partial_every=1, colab_partial_max_mb=1)
        write(self.home / "projects/demo/project.json", {"kernel_prefix": "kr", "outputs": ["big.bin"]})
        self.slow_job()
        job = self.home / "projects/demo/run_job.py"
        job.write_text(job.read_text().replace("    while", "    (out / 'train.log').write_text('step 1')\n"
                       "    (out / 'big.bin').write_bytes(bytes(2 * 1024 * 1024))\n    while"))
        self.on_colab("c")
        self.tick(); self.tick()
        vm = self.fake / "colab/kr-t-c"
        for _ in range(100):
            if "partial_time" in (vm / "kr_status.json").read_text():
                break
            time.sleep(0.1)
        self.assertIsInstance(json.loads((vm / "kr_status.json").read_text())["partial_time"], float)
        with zipfile.ZipFile(vm / "kr_partial.zip") as z:
            names = set(z.namelist())
        self.assertLessEqual({"train.log", "kr-t-c.log"}, names)
        self.assertNotIn("big.bin", names)

    def test_partial_zip_can_be_turned_off(self):
        """Runs the launcher with a job whose first wait times out at once, so no 30 s pass before the check."""
        vm = self.tmp / "vm"
        vm.mkdir()
        config = json.dumps({"slug": "s", "pattern": ".*", "every": 0, "max_bytes": 100})
        stub = """
import subprocess
class Popen:
    waits = 0
    def __init__(self, *a, **kw): pass
    def wait(self, timeout):
        Popen.waits += 1
        if Popen.waits == 1: raise subprocess.TimeoutExpired("job", timeout)
        return 0
subprocess.Popen = Popen
"""
        code = stub + LAUNCHER.format(config=config).replace("/content", vm.as_posix()) + "\nprint(Popen.waits)\n"
        r = subprocess.run([sys.executable, "-"], input=code.encode(), capture_output=True)
        self.assertEqual(r.stdout.split(), [b"2"], r.stderr)    # the timeout branch was taken once
        self.assertTrue((vm / "kr_result.zip").exists())
        self.assertFalse((vm / "kr_partial.zip").exists())

    def partial_job(self, every=1):
        """A slow job that writes a log file; returns once it is running."""
        self.config(colab_partial_every=every)
        self.slow_job()
        job = self.home / "projects/demo/run_job.py"
        job.write_text(job.read_text().replace("    while", "    (out / 'train.log').write_text('step 1')\n    while"))
        self.on_colab("c")
        self.tick(); self.tick()

    def wait_for_partial(self):
        for _ in range(60):
            self.tick()
            if "partial_files" in self.state()["methods"]["c"]:
                return
            time.sleep(0.1)
        self.fail(f"no partial results: {self.state()}")

    def test_partial_results_come_back_while_the_job_runs(self):
        self.partial_job()
        self.wait_for_partial()
        r = self.state()["methods"]["c"]
        self.assertEqual(r["status"], "running")
        self.assertIn("train.log", r["partial_files"])
        self.assertEqual((self.home / "runs/t/c/output/train.log").read_text(), "step 1")

    def test_lost_vm_keeps_the_last_partial_results(self):
        self.partial_job()
        self.wait_for_partial()
        write(self.fake / "gone", "")
        self.tick()
        r = self.state()["methods"]["c"]
        self.assertEqual(r["status"], "error")
        self.assertIn("partial results from", r["last_error"])
        self.assertTrue((self.home / "runs/t/c/output/train.log").exists())

    def test_lost_vm_without_partial_says_nothing_about_partial(self):
        self.partial_job(every=0)
        write(self.fake / "gone", "")
        self.tick()
        r = self.state()["methods"]["c"]
        self.assertEqual(r["status"], "error")
        self.assertNotIn("partial", r["last_error"])

    def test_broken_partial_zip_keeps_the_old_files(self):
        """every=600: the launcher writes no partial zip and reports only every 30 s, so the test can play its part."""
        self.partial_job(every=600)
        vm = self.fake / "colab/kr-t-c"

        def publish(stamp, text, broken=False):
            with zipfile.ZipFile(vm / "kr_partial.zip", "w") as z:     # stored, so the bytes can be damaged below
                z.writestr("train.log", text)
                z.writestr("z.log", "AAAA")
            if broken:                                                  # opens fine, fails on the second file
                p = vm / "kr_partial.zip"
                p.write_bytes(p.read_bytes().replace(b"AAAA", b"BBBB"))
            write(vm / "kr_status.json", {"state": "running", "time": time.time(), "partial_time": stamp})
            self.tick()
            return (self.home / "runs/t/c/output/train.log").read_text()

        self.assertEqual(publish(100.0, "one"), "one")
        self.assertEqual(publish(100.0, "same stamp"), "one")           # not newer: not fetched again
        self.assertEqual(publish(200.0, "two", broken=True), "one")
        self.assertEqual(self.state()["methods"]["c"]["partial_at"], 100.0)
        self.assertEqual(publish(300.0, "three"), "three")

    def test_short_job_has_no_partial_and_its_final_result(self):
        self.config(colab_partial_every=600)
        self.on_colab("c")
        self.until("complete")
        self.assertNotIn("partial_files", self.state()["methods"]["c"])
        self.assertTrue((self.home / "runs/t/c/output/metrics.json").exists())

    def test_finished_job_does_not_fetch_partial_again(self):
        self.partial_job()
        self.wait_for_partial()
        self.let_jobs_end()
        self.until("complete")
        before = len(self.calls("download"))
        self.tick(); self.tick()
        self.assertEqual(len(self.calls("download")), before)

    def test_what_colab_cannot_do_is_refused(self):
        write(self.home / "projects/demo/project.json", {"datasets": ["a/b"]})
        self.assertIn("datasets", self.on_colab("c", ok=False))
        write(self.home / "projects/demo/project.json", {})
        self.config(tracking="github")
        self.assertIn("local", self.on_colab("c", ok=False))

    def test_bad_partial_settings_are_refused(self):
        for key, value in (("colab_partial_every", -5), ("colab_partial_every", "10m"),
                           ("colab_partial_max_mb", "10"), ("colab_partial_max_mb", 0)):
            self.config(**{"colab_partial_every": 600, "colab_partial_max_mb": 10, key: value})
            self.assertIn(key, self.on_colab("c", ok=False))
        self.assertFalse((self.home / "runs").exists())
        self.assertEqual(self.calls("new"), [])
        self.config(colab_partial_max_mb=10)
        self.on_colab("c")
        self.config(colab_partial_max_mb="big")            # edited after queuing: still no VM
        self.tick()
        self.assertEqual(self.calls("new"), [])
        self.assertIn("colab_partial_max_mb", self.state()["methods"]["c"]["last_error"])

    def test_bad_setting_after_interrupted_send_still_stops_the_left_vm(self):
        """A send cut off after 'colab new' leaves a VM; a bad setting edited in afterwards must not keep it on."""
        self.on_colab("c")
        write(self.fake / "crash", "")                      # 'colab new' makes the VM, then the send dies
        self.env["GITHUB_ACTIONS"] = "true"
        self.run_cli("tick", ok=False)
        self.assertEqual(self.states(), {"c": "sending"})
        self.assertEqual(self.vms(), ["kr-t-c"])            # the VM was left behind
        del self.env["GITHUB_ACTIONS"]
        self.config(colab_partial_every=-5)                 # user edits config.json to a bad value
        self.tick(); self.tick()
        self.assertEqual(self.vms(), [])                    # left VM stopped although the setting is bad
        self.assertTrue(self.calls("stop"))                 # the left VM was stopped, not just forgotten
        self.assertEqual(len(self.calls("new")), 1)         # no new VM with a bad setting
        st = self.state()["methods"]["c"]
        self.assertEqual(st["status"], "waiting")
        self.assertIn("colab_partial_every", st["last_error"])
        self.config(colab_partial_every=600)                # setting fixed: the job runs normally
        self.until("complete")
        self.assertEqual(len(self.calls("new")), 2)
        self.assertEqual(self.vms(), [])

    def test_unzippable_file_does_not_end_a_running_job(self):
        """zipfile refuses a file dated before 1980; the date is fixed before the final pack, which must not skip files."""
        vm = self.tmp / "vm"
        write(vm / "kr_out/old.log", "x")
        os.utime(vm / "kr_out/old.log", (0, 0))
        config = json.dumps({"slug": "s", "pattern": ".*", "every": 0.01, "max_bytes": 100})
        stub = f"""
import os, subprocess, time
class Popen:
    waits = 0
    def __init__(self, *a, **kw): pass
    def wait(self, timeout):
        Popen.waits += 1
        if Popen.waits == 1:
            time.sleep(0.1)
            raise subprocess.TimeoutExpired("job", timeout)
        os.utime({str(vm / "kr_out/old.log")!r})
        return 0
subprocess.Popen = Popen
"""
        code = stub + LAUNCHER.format(config=config).replace("/content", vm.as_posix())
        r = subprocess.run([sys.executable, "-"], input=code.encode(), capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((vm / "kr_partial.zip").exists())        # the partial pack skipped the file and went on
        self.assertTrue((vm / "kr_result.zip").exists())

    def test_signed_out_is_a_clear_failure(self):
        self.on_colab("c")
        write(self.fake / "signedout", "")
        start = time.time()
        self.tick()
        self.assertLess(time.time() - start, 30)            # must not wait for a job that was never started
        self.assertEqual(self.states(), {"c": "waiting"})
        self.assertIn("colab sessions", self.state()["methods"]["c"]["last_error"])

    def test_silent_job_is_an_error(self):
        self.slow_job()
        self.on_colab("c")
        self.tick()
        write(self.fake / "colab/kr-t-c/kr_status.json", {"state": "running", "time": time.time() - 3600})
        self.tick()
        self.assertEqual(self.states(), {"c": "error"})
        self.assertEqual(len(self.calls("stop")), 2)         # before sending, and to free the VM


if __name__ == "__main__":
    unittest.main()

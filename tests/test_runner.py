"""Runs the real CLI against a fake Kaggle CLI in a temp folder. No account, network or GPU is touched.
Run: python -m unittest discover tests"""
import json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
FAKE_CLI = r'''
import json, os, pathlib, re, sys
D = pathlib.Path(os.environ["FAKE_DIR"]); a = sys.argv[1:]
if a[:2] == ["kernels", "push"]:
    d = pathlib.Path(a[a.index("-p") + 1])
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = meta["id"].split("/")[1]
    if (D / "reject").exists(): print("409 Conflict: too many sessions"); sys.exit(1)
    (D / slug).write_text("queued")
    (D / (slug + ".meta.json")).write_text(json.dumps(dict(meta, args=a)))
    (D / (slug + ".main.py")).write_text((d / "main.py").read_text(encoding="utf-8"), encoding="utf-8")
    with open(D / "pushes.txt", "a") as f: f.write(slug + "\n")
    if (D / "crash").exists(): (D / "crash").unlink(); os.kill(os.getppid(), 9)
    if (D / "instant").exists(): (D / slug).write_text("complete")
    print("Kernel version 1 successfully pushed.")
elif a[:2] == ["kernels", "status"]:
    f = D / a[2].split("/")[1]
    print(f'{a[2]} has status "KernelWorkerStatus.{f.read_text().upper()}"' if f.exists() else "Connection error")
elif a[:2] == ["kernels", "output"]:
    pat = a[a.index("--file-pattern") + 1]; p = pathlib.Path(a[a.index("-p") + 1])
    for name in ["x.log", "metrics.json", "meta.json", "submission.csv", "lora/adapter_model.safetensors"]:
        if re.match(pat, name):
            (p / name).parent.mkdir(parents=True, exist_ok=True); (p / name).write_text('{"score": 0.5}')
'''


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home, self.fake = self.tmp / "ho me ğ", self.tmp / "fake"     # spaces and non-ASCII paths must work
        self.fake.mkdir()
        self.home.mkdir()
        for f in ("runner.py", "kaggle_backend.py", "colab_backend.py", "kaggle_entry.py"):
            shutil.copy(SRC / f, self.home / f)
        self.config()
        write(self.home / "projects/demo/project.json", {"kernel_prefix": "kr"})
        write(self.home / "projects/demo/run_job.py", "def run(job, root, out): return {'score': job['x']}\n")
        write(self.home / "job.json", {"x": 1})
        write(self.tmp / "fake_cli.py", FAKE_CLI)
        self.env = {**os.environ, "KAGGLE_CLI": str(self.tmp / "fake_cli.py"), "FAKE_DIR": str(self.fake),
                    "GITHUB_ACTIONS": "", "PYTHONIOENCODING": "utf-8"}
        for k in ("GITHUB_OUTPUT", "GH_DISPATCH_TOKEN", "GITHUB_REPOSITORY"):
            self.env.pop(k, None)

    def config(self, **kw):
        write(self.home / "config.json", {"kaggle_user": "u", "max_parallel": 2, "tracking": "local", **kw})

    def run_cli(self, *args, ok=True, cwd=None):
        r = subprocess.run([sys.executable, "runner.py", *args], cwd=cwd or self.home, env=self.env,
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode == 0, ok, f"{args}: {r.returncode}\n{r.stdout}{r.stderr}")
        return r.stdout + r.stderr

    def queue(self, method, task="t", *extra, ok=True, yes=True):
        return self.run_cli("queue", "--task", task, "--method", method, "--job", "job.json",
                            *(["--yes"] if yes else []), *extra, ok=ok)

    def tick(self, *extra):
        self.env["GITHUB_ACTIONS"] = "true"
        try:
            return self.run_cli("tick", *extra)
        finally:
            self.env["GITHUB_ACTIONS"] = ""

    def states(self, task="t"):
        st = json.loads((self.home / f"runs/{task}/state.json").read_text(encoding="utf-8"))
        return {m: r["status"] for m, r in st["methods"].items()}

    def pushes(self):
        p = self.fake / "pushes.txt"
        return p.read_text().split() if p.exists() else []

    def kernel(self, slug, status):
        (self.fake / slug).write_text(status)


class RunnerTest(Base):
    # --- queue ---
    def test_queue_without_yes_is_a_dry_run(self):
        out = self.queue("a", yes=False)
        self.assertIn("kr-t-a", out)
        self.assertIn("--yes", out)
        self.assertFalse((self.home / "runs").exists())

    def test_gpu_is_opt_in(self):
        self.queue("a")
        write(self.home / "job.json", {"x": 1, "gpu": True})
        self.queue("b")
        self.tick()
        meta = {m: json.loads((self.fake / f"kr-t-{m}.meta.json").read_text()) for m in "ab"}
        self.assertEqual((meta["a"]["enable_gpu"], meta["b"]["enable_gpu"]), ("false", "true"))
        self.assertNotIn("--accelerator", meta["a"]["args"])
        self.assertIn("--accelerator", meta["b"]["args"])
        self.assertEqual(meta["a"]["is_private"], "true")

    def test_datasets_and_competitions_reach_kaggle(self):
        write(self.home / "projects/demo/project.json", {"datasets": ["me/data"], "competitions": ["titanic"]})
        self.queue("a")
        self.tick()
        meta = json.loads((self.fake / "kr-t-a.meta.json").read_text())
        self.assertEqual((meta["dataset_sources"], meta["competition_sources"]), (["me/data"], ["titanic"]))

    def test_same_kernel_name_is_refused(self):
        self.queue("b-c", task="a")
        self.assertIn("kr-a-b-c", self.queue("c", task="a-b", ok=False))

    def test_bad_or_long_names_are_refused(self):
        for name in ("../x", "A b", "x" * 60):
            self.queue(name, ok=False)

    def test_secret_files_are_refused(self):
        write(self.home / "projects/demo/project.json", {"include": ["*"]})
        write(self.home / "projects/demo/.env", "TOKEN=1")
        self.assertIn(".env", self.queue("a", ok=False))

    def test_missing_runner_module_is_refused(self):
        (self.home / "projects/demo/run_job.py").unlink()
        self.assertIn("run_job", self.queue("a", ok=False))

    def test_placeholder_user_is_refused(self):
        self.config(kaggle_user="your-kaggle-username")
        self.assertIn("kaggle_user", self.queue("a", ok=False))

    def test_prepare_and_package_repo(self):
        repo = self.tmp / "code"
        write(repo / "src/lib.py", "V = 7\n")
        write(repo / ".gitignore", "local.py\n")
        write(repo / "local.py", "")
        git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                        check=True, capture_output=True)
        git("init", "-q"); git("add", "."); git("commit", "-qm", "x")
        write(self.home / "projects/demo/project.json", {"repo": "../code", "pythonpath": ["src"]})
        write(self.home / "projects/demo/run_job.py", "import lib\ndef run(job, root, out): return {'v': lib.V}\n")
        self.assertIn("prepare", self.queue("a", ok=False))
        self.run_cli("prepare", "--task", "t", "--method", "a")
        write(self.home / "work/t/a/src/new.py", "")                     # new uncommitted files are packaged too
        write(self.home / "work/t/a/local.py", "")                       # git-ignored files are not
        out = self.queue("a")
        self.assertIn("src/new.py", out)
        self.assertNotIn("local.py", out)
        self.assertEqual(self.run_package("t", "a")["v"], 7)

    # --- generated kernel ---
    def run_package(self, task, method, ok=True):
        out = self.tmp / "out"
        env = {**self.env, "KR_PKG_ROOT": str(self.tmp / "pkg"), "KR_OUT_DIR": str(out)}
        r = subprocess.run([sys.executable, str(self.home / f"runs/{task}/{method}/package/main.py")], env=env,
                           capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode == 0, ok, r.stdout + r.stderr)
        return json.loads((out / ("metrics.json" if ok else "error.json")).read_text(encoding="utf-8"))

    def test_generated_kernel_runs_and_reports_errors(self):
        self.queue("a")
        self.assertEqual(self.run_package("t", "a"), {"score": 1})
        self.assertEqual(json.loads((self.tmp / "out/meta.json").read_text())["method"], "a")
        write(self.home / "job.json", {})
        self.queue("a")
        self.assertIn("KeyError", self.run_package("t", "a", ok=False)["traceback"])

    # --- queue progress ---
    def test_limit_counts_all_tasks(self):
        self.queue("a"); self.queue("b"); self.queue("a", task="z")
        self.tick()
        self.assertEqual(len(self.pushes()), 2)
        self.assertEqual(self.states("z"), {"a": "waiting"})
        self.kernel("kr-t-a", "complete")
        self.tick()
        self.assertEqual(self.states("z"), {"a": "queued"})

    def test_network_error_keeps_state_and_small_files_only(self):
        self.queue("a"); self.queue("b")
        self.tick()
        self.kernel("kr-t-a", "complete"); (self.fake / "kr-t-b").unlink()
        self.tick()
        self.assertEqual(self.states(), {"a": "complete", "b": "queued"})
        out = self.home / "runs/t/a/output"
        self.assertTrue((out / "metrics.json").exists())
        self.assertFalse((out / "lora").exists() or (out / "submission.csv").exists())

    def test_extra_outputs(self):
        write(self.home / "projects/demo/project.json", {"outputs": ["*.csv"]})
        self.queue("a"); self.tick(); self.kernel("kr-t-a", "complete"); self.tick()
        self.assertTrue((self.home / "runs/t/a/output/submission.csv").exists())

    def test_rejected_push_is_retried_and_requeue_clears_output(self):
        self.queue("a"); self.tick()
        self.assertIn("still", self.queue("a", ok=False))                # active on Kaggle
        self.kernel("kr-t-a", "error"); self.tick()
        self.queue("a")
        (self.fake / "reject").touch()
        self.tick()
        self.assertEqual(self.states(), {"a": "waiting"})
        self.assertFalse((self.home / "runs/t/a/output").exists())
        self.assertIn("409", self.run_cli("status"))
        (self.fake / "reject").unlink()
        self.tick()
        self.assertEqual(self.states(), {"a": "queued"})
        self.assertNotIn("409", self.run_cli("status"))

    def test_watch_runs_queue_to_the_end_and_compare(self):
        (self.fake / "instant").touch()
        for m in "abc":
            self.queue(m)
        self.run_cli("watch", "--interval", "0")
        self.assertEqual(set(self.states().values()), {"complete"})
        self.assertEqual(len(self.pushes()), 3)
        self.assertIn("| a | 0.5 |", self.run_cli("compare", "--task", "t"))

    def test_crash_right_after_push_does_not_push_twice(self):
        (self.fake / "instant").touch(); (self.fake / "crash").touch()
        self.queue("a")
        self.run_cli("watch", "--interval", "0", ok=False)
        self.run_cli("watch", "--interval", "0")
        self.assertEqual(self.pushes(), ["kr-t-a"])
        self.assertEqual(self.states(), {"a": "complete"})

    def test_crash_during_rerun_does_not_accept_the_old_result(self):
        (self.fake / "instant").touch()
        self.queue("a"); self.run_cli("watch", "--interval", "0")
        self.queue("a"); (self.fake / "crash").touch()
        self.run_cli("watch", "--interval", "0", ok=False)
        self.run_cli("watch", "--interval", "0")
        self.assertEqual(self.states(), {"a": "error"})
        self.assertEqual(len(self.pushes()), 2)

    def test_second_watch_is_refused(self):
        self.queue("a")
        p = subprocess.Popen([sys.executable, "-u", "runner.py", "watch", "--interval", "30"], cwd=self.home, env=self.env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            p.stdout.readline()                                          # first note: it holds the lock now
            self.assertIn("already", self.run_cli("watch", ok=False))
        finally:
            p.kill(); p.communicate()

    # --- GitHub tracking ---
    def test_tick_only_in_actions_and_watch_only_local(self):
        self.assertIn("GitHub Actions", self.run_cli("tick", ok=False))
        self.config(tracking="github")
        self.assertIn("github", self.run_cli("watch", ok=False))

    def test_token_only_in_the_sent_copy(self):
        self.queue("a")
        self.env.update(GH_DISPATCH_TOKEN="secret123", GITHUB_REPOSITORY="u/r", GITHUB_REF_NAME="main")
        self.tick()
        self.assertIn("secret123", (self.fake / "kr-t-a.main.py").read_text(encoding="utf-8"))
        leaked = [p for p in self.home.rglob("*") if p.is_file() and b"secret123" in p.read_bytes()]
        self.assertEqual(leaked, [])

    def test_github_mode_round_trip(self):
        self.config(tracking="github")
        self.env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
        git = lambda cwd, *a: subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True, env=self.env)
        git(self.tmp, "init", "-q", "--bare", "-b", "main", "remote.git")
        git(self.home, "init", "-q", "-b", "main"); git(self.home, "add", "."); git(self.home, "commit", "-qm", "init")
        git(self.home, "remote", "add", "origin", str(self.tmp / "remote.git")); git(self.home, "push", "-qu", "origin", "main")
        write(self.home / "private-notes.txt", "x")                      # unrelated files must not be committed
        self.queue("a")
        git(self.tmp, "clone", "-q", "remote.git", "actions")
        ci = self.tmp / "actions"
        self.assertFalse((ci / "private-notes.txt").exists())
        self.env["GITHUB_ACTIONS"] = "true"
        self.run_cli("tick", "--git", cwd=ci)
        self.kernel("kr-t-a", "complete")
        self.run_cli("tick", "--git", cwd=ci)
        self.assertTrue((ci / "notification.txt").exists())
        git(self.home, "pull", "-q")
        self.assertEqual(self.states(), {"a": "complete"})


if __name__ == "__main__":
    unittest.main()

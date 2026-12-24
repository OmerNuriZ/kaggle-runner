"""Everything that talks to Kaggle. colab_backend.py offers the same names for Google Colab.

A backend module provides: NAME, DEFAULTS (its config.json keys), GPU_SETTING, LIMIT_SETTING, STOP_AFTER, SAME_NAME_KEEPS_RESULT,
check(project, cfg), describe(user, slug), notes(project, size), push, status, retry_after, pull, pull_partial, release.
To run jobs somewhere else (your own server, another cloud), write another module like these two and list it in BACKENDS in runner.py."""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

STATUS = {"COMPLETE": "complete", "ERROR": "error", "RUNNING": "running", "QUEUED": "queued",
          "CANCEL_REQUESTED": "cancelled", "CANCEL_ACKNOWLEDGED": "cancelled"}
NAME = "Kaggle"
DEFAULTS = {"accelerator": "NvidiaTeslaT4", "max_parallel": 2}
GPU_SETTING, LIMIT_SETTING = "accelerator", "max_parallel"
STOP_AFTER = False                  # Kaggle ends the machine with the job
SAME_NAME_KEEPS_RESULT = True       # a kernel sent again under the same name still shows the old version's result for a while


def check(project, cfg):
    """Why this project cannot run here, or an empty string."""
    return ""


def describe(user, slug):
    return f"kernel:   {user}/{slug} (private)"


def notes(project, size):
    """Lines for the queue summary. Models and checkpoints stay on Kaggle, so nothing is said about them."""
    return ["WARNING: Kaggle may reject code this large; put big files in a Kaggle dataset"] if size > 900_000 else []



def _cli(*args):
    fake = os.environ.get("KAGGLE_CLI")                    # tests only
    if fake:
        cmd = [sys.executable, fake]
    elif importlib.util.find_spec("kaggle"):
        cmd = [sys.executable, "-m", "kaggle"]             # no .bat shim on Windows: cmd.exe would break the output regex
    elif shutil.which("kaggle"):
        cmd = [shutil.which("kaggle")]
    else:
        sys.exit("Kaggle CLI not found. Install it with: python -m pip install kaggle==2.2.5 six")
    r = subprocess.run([*cmd, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return r.returncode, (r.stdout + r.stderr).strip()


def push(package, request, user, accelerator, notify=None):
    """Send package/main.py as a private kernel. Returns (ok, text).
    notify: {repo, ref, slug, token} for the finish signal; it is written only to the temporary copy that is sent."""
    code = (Path(package) / "main.py").read_text(encoding="utf-8")
    if notify:
        code = code.replace("NOTIFY = None", f"NOTIFY = {notify!r}", 1)
    meta = {"id": f"{user}/{request['slug']}", "title": request["slug"].replace("-", " "), "code_file": "main.py",
            "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": str(request["gpu"]).lower(), "enable_internet": "true",
            "dataset_sources": request["datasets"], "competition_sources": request["competitions"],
            "kernel_sources": [], "model_sources": []}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "main.py").write_text(code, encoding="utf-8")
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        _, text = _cli("kernels", "push", "-p", tmp, *(["--accelerator", accelerator] if request["gpu"] else []))
    return "successfully pushed" in text, text


def status(user, slug):
    """Returns (state, text). Anything that is not Kaggle's own status field, such as a network error, is 'unknown'."""
    _, text = _cli("kernels", "status", f"{user}/{slug}")
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text)
    return (STATUS.get(m.group(1), "unknown") if m else "unknown"), text


def retry_after(text):
    """A rejected job is tried again in the next round."""
    return 0


def pull(user, slug, dest, pattern):
    """Download the result files whose path matches pattern (a regex from runner.py). Returns file names, empty if it failed."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    code, _ = _cli("kernels", "output", f"{user}/{slug}", "-p", str(dest), "--file-pattern", pattern)
    return [] if code else sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())


def pull_partial(user, slug, dest, since):
    """Kaggle gives no files before the job ends."""
    return since, []


def release(user, slug):
    """Nothing to stop: Kaggle ends the machine with the job."""
    return True, ""

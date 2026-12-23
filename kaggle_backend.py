"""Everything that talks to Kaggle: push, status, pull.
colab_backend.py has the same functions for Google Colab. To run jobs somewhere else (your own server, another cloud), add another module
like these two and list it in BACKENDS in runner.py."""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

STATUS = {"COMPLETE": "complete", "ERROR": "error", "RUNNING": "running", "QUEUED": "queued",
          "CANCEL_REQUESTED": "cancelled", "CANCEL_ACKNOWLEDGED": "cancelled"}
DEFAULT_OUTPUTS = ["metrics.json", "meta.json", "error.json", "pip_freeze.txt", "*.log"]   # models and checkpoints stay on Kaggle

RETRY_AFTER = 0                                            # a rejected job is tried again in the next round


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


def output_pattern(outputs):
    globs = "|".join(re.escape(g).replace(r"\*", ".*") for g in [*DEFAULT_OUTPUTS, *outputs])
    return rf"^(.*/)?({globs})$"


def pull(user, slug, dest, outputs=()):
    """Download the small result files (plus the given glob patterns). Returns file names, empty if the download failed."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    code, _ = _cli("kernels", "output", f"{user}/{slug}", "-p", str(dest), "--file-pattern", output_pattern(outputs))
    return [] if code else sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())


def release(user, slug):
    """Nothing to stop: Kaggle ends the machine with the job."""
    return True, ""

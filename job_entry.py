"""Runs on the job's machine (Kaggle or Colab), inside the unpacked package. The generated main.py calls main(JOB, ROOT).
pip install -> setup commands -> your module's run(job, root, out) -> metrics.json + meta.json (or error.json)."""
import importlib, json, platform, subprocess, sys, time, traceback
from pathlib import Path


def main(job, root):
    root, out, t0 = Path(root), Path(job["out_dir"]), time.time()
    out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    try:
        if job["pip"]:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *job["pip"]], check=True)
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (out / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
        for cmd in job["setup"]:
            subprocess.run([sys.executable if c == "python" else c for c in cmd], cwd=root, check=True)
        sys.path[:0] = [str(root), *(str(root / p) for p in job["pythonpath"])]
        metrics = importlib.import_module(job["runner"]).run(job, root, out)
        save("metrics.json", metrics)
        save("meta.json", {**{k: job[k] for k in ("project", "task", "method", "commit", "dirty", "code_sha256")},
                           "python": platform.python_version(), "seconds": round(time.time() - t0, 1)})
        print("DONE", json.dumps(metrics, ensure_ascii=False)[:500])
    except BaseException:
        save("error.json", {"traceback": traceback.format_exc()})
        raise

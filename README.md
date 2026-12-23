# kaggle-runner

Queue experiments on Kaggle's free GPUs, let them run one after another, and compare the results. Use it from the command line, or tell an AI agent (Claude Code or any tool that reads `AGENTS.md`) what you want to find out and let it write and queue the methods. Nothing is queued until you approve it.

- Each method is packaged from your code and runs as a **private** Kaggle kernel.
- The queue survives restarts and never runs more than `max_parallel` jobs at once.
- Metrics, logs and package versions come back to `runs/`; models and checkpoints stay on Kaggle.
- Standard library only, plus the Kaggle CLI.

## Quick start

You need Python 3.10+, git and a Kaggle account. GPU and internet access on Kaggle require a phone-verified account.

1. On GitHub choose **Use this template → Create a new repository → Private**, then clone it.
2. `python -m pip install kaggle==2.2.5 six`
3. Sign the Kaggle CLI in with your API token, as described in the [Kaggle CLI docs](https://github.com/Kaggle/kaggle-cli). Keep the token out of this folder.
4. Put your Kaggle username in `config.json`.
5. Run the example (no GPU):

```
python runner.py queue --task demo --method random --job projects/example/jobs/random.json
python runner.py queue --task demo --method random --job projects/example/jobs/random.json --yes
python runner.py queue --task demo --method grid --job projects/example/jobs/grid.json --yes
python runner.py watch
python runner.py compare --task demo --sort abs_error --asc
```

The first command is a dry run: it shows what would be sent. Only `--yes` queues it.

## Your own project

Copy `projects/example` to `projects/<name>` and write `run_job.py`:

```python
def run(job, root, out):   # job: your job file, root: unpacked code, out: folder for result files
    ...
    return {"accuracy": 0.91}
```

A job file holds your parameters. Three keys are special: `"gpu": true` asks for a GPU (off by default), `"mode"` picks an entry of `runners`, and `"pip"`/`"setup"` replace the project's lists.

`project.json` (every field is optional):

| field | default | meaning |
|---|---|---|
| `repo` | none | path (relative to this folder) or URL of your code repo; without it only the project folder is packaged |
| `include` | `["*.py"]` | files to package, as patterns; `*` also crosses folders |
| `pythonpath` | `[]` | folders inside the package to import from, e.g. `["src"]` |
| `pip` | `[]` | packages to install, best pinned: `["trl==1.19.0"]` |
| `setup` | `[]` | commands to run first, e.g. `[["python", "build_db.py"]]` |
| `datasets` | `[]` | Kaggle datasets, `["owner/name"]`; mounted under `/kaggle/input` |
| `competitions` | `[]` | competition data; accept the rules on Kaggle first |
| `outputs` | `[]` | extra files to download, e.g. `["*.csv"]` |
| `runners` | `{}` | `mode` → module with a `run` function; the default is `run_job` |
| `kernel_prefix` | `"kr"` | kernels are named `<prefix>-<task>-<method>` |

With a `repo`, every method gets its own copy: `python runner.py prepare --task T --method M` clones it to `work/T/M`. Change the code there, then queue. Your original repo is never touched.

The package keeps your repo's folders, and `setup` commands run from the package root. If a script writes its output to the current folder but your code looks for it next to the script, change folder first:

```json
"setup": [["python", "-c", "import os, runpy; os.chdir('src/data'); runpy.run_path('build_db.py', run_name='__main__')"]]
```

## Commands

| command | what it does |
|---|---|
| `prepare` | copy the repo for one method |
| `queue` | show the job; with `--yes`, queue it |
| `watch` | send, wait, download until the queue is empty; stop and restart it whenever you like |
| `status` | state of every job and the last error |
| `compare` | table of metrics for a task |

A job that Kaggle rejects stays in the queue and is retried. To drop it, stop `watch` and delete `runs/<task>/<method>/` and its entry in `runs/<task>/state.json`. Jobs already running are cancelled on Kaggle's website.

`watch` works on any machine that stays on, including your own server.

## Tracking while your computer is off (optional)

GitHub Actions can do the work of `watch`. In your **private** copy:

1. Set `"tracking": "github"` in `config.json`, commit and push.
2. Add two repository secrets (Settings → Secrets and variables → Actions):
   - `KAGGLE_API_TOKEN`: your Kaggle API token.
   - `GH_DISPATCH_TOKEN`: a fine-grained GitHub token for **this repository only**, with only **Actions: read and write**, and an expiry date.

`queue --yes` then commits and pushes the request, and each Kaggle job signals GitHub when it ends. Run `git pull` to get the results.

## Security

- **The finish-signal token is readable by your job.** With GitHub tracking, `GH_DISPATCH_TOKEN` is placed in the private kernel's code. Code or packages running in the job could read it and start, stop or disable workflows in that repo. With the permissions above it cannot change files or read secrets. Never make those kernels public, and do not use a broader token. Local tracking has no such token.
- The workflows do nothing in a public repo.
- Files that look like credentials (`.env`, `kaggle.json`, `*.pem`, ...) are refused, and git-ignored files of your repo are never packaged. This is a safety net, not a full secret scan.
- `.claude/settings.json` makes Claude Code ask before `--yes`. It is a guard against mistakes, not a sandbox: modes that skip permission prompts, or other agents, may not honour it.
- Jobs run with internet access. Read code you did not write before queueing it.

## Tests

`python -m unittest discover tests` uses a fake Kaggle CLI and never touches your account.

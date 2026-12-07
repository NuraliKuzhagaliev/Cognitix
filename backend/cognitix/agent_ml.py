"""ML-engineer agent: writes its own YOLO training + ONNX export script, proves it with a smoke test, and asks a
human to approve the code before full training runs.

Safety: the code lives in its own run folder, is checked statically (allowed imports, no shell / network / eval),
and runs in a separate process with a timeout and an environment without API keys. A separate process is NOT a
real sandbox; the human approval of the code before the full run is the actual control.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

from . import db, harness, jobs, service

MAX_SMOKE_ATTEMPTS = 4
MAX_TRAIN_HOURS = 72.0  # hard upper bound for a human-approved safety limit
SMOKE_TIMEOUT_S = 420
SCRIPT = "train_agent.py"
ALLOWED_IMPORTS = {
    "argparse", "json", "pathlib", "time", "sys", "math", "os", "typing", "shutil", "dataclasses", "datetime",
    "ultralytics", "torch", "yaml", "numpy", "cv2", "onnx", "onnxruntime", "random", "logging", "warnings",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ATTRS = {"system", "popen", "spawnl", "spawnv", "execv", "execl", "remove", "unlink", "rmtree", "rmdir",
                "kill", "fork", "putenv"}

INTERFACE = f"""Contract for `{SCRIPT}` (the Cognitix server runs it as a separate process):

    python {SCRIPT} --data <path to data.yaml> --out <output dir> --epochs <int> --imgsz <int> --patience <int>

Requirements:
- Fine-tune an Ultralytics YOLO detector starting from the local weights file passed via env COGNITIX_BASE_WEIGHTS
  (yolo11n.pt; there is no internet access for downloads). device="cpu", workers=0 (Windows), seed 0.
- `--epochs` is a ceiling: pass `--patience` as Ultralytics `patience=` so training stops once validation stops
  improving. Do not use Ultralytics `time=` (it stretches training to fill the time). The server stops the process
  if it runs past the approved safety limit.
- After training, validate the best weights on the val split and export them to ONNX: opset 17, static imgsz,
  dynamic=False, simplify=False. The ONNX output must be [1, 4+nc, N] (standard YOLOv8/YOLO11 detect head).
- Write `<out>/result.json` with exactly: {{"weights": str, "onnx": str, "metrics": {{"map50": float,
  "map50_95": float, "precision": float, "recall": float}}, "epochs": int, "imgsz": int, "device": "cpu",
  "duration_s": float}}. Metrics must come from the validation run (box.map50, box.map, box.mp, box.mr).
- Print progress lines; exit code 0 only on success.
- Allowed imports: {sorted(ALLOWED_IMPORTS)}. No subprocess, sockets, eval/exec, file deletion.

For reference, the platform's built-in trainer (backend/cognitix/ml/train.py) does the same job; you must write your
own script, you may follow the same approach."""

SYSTEM = f"""You are the ML engineer agent of Cognitix. Write a training and export script for the user's dataset,
prove it works with a smoke test, then ask the human to approve it for full training.
Workflow: inspect_dataset -> read_interface -> write_code -> run_smoke_test -> (read_log, fix, re-test) ->
request_approval -> start_full_training (only after APPROVED) -> finish.
You have at most {MAX_SMOKE_ATTEMPTS} smoke tests. Choose the epoch ceiling, patience and imgsz for the
dataset size: training runs until validation stops improving, not for a fixed time; max_hours is only a safety limit
sized from the smoke test's epoch time. Explain your choices briefly in request_approval."""


def run_dir(rid: str) -> Path:
    return service.config.DATA_DIR / "agent_runs" / rid / "code"


def _latest_dataset(pid: str) -> dict:
    ds = service.list_datasets(pid)
    if not ds:
        raise ValueError("No dataset version yet: build one in Validate first.")
    return ds[0]


def _inspect(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    ds = _latest_dataset(ctx.project_id)
    d = service.dataset_dir(ctx.project_id, ds["version"])
    yaml_text = (d / "data.yaml").read_text(encoding="utf-8")
    sizes = set()
    for img in list((d / "images" / "train").glob("*.jpg"))[:5]:
        im = cv2.imread(str(img))
        sizes.add(f"{im.shape[1]}x{im.shape[0]}")
    labels = list((d / "labels" / "train").glob("*.txt"))
    sample = "\n".join(f"{p.name}: {p.read_text().strip()[:120] or '(empty: negative frame)'}" for p in labels[:4])
    return harness.ToolResult(text=f"Dataset v{ds['version']} at {d}\nstats: {json.dumps(ds['stats'])}\n"
                                   f"data.yaml:\n{yaml_text}\nimage sizes: {sorted(sizes)}\nlabel samples:\n{sample}\n"
                                   f"CPU: {os.cpu_count()} logical cores; no GPU is used.")


def _interface(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    ref = (Path(__file__).parent / "ml" / "train.py").read_text(encoding="utf-8")
    return harness.ToolResult(text=INTERFACE + "\n\n--- backend/cognitix/ml/train.py (reference) ---\n" + ref[:9000])


def static_check(code: str) -> list[str]:
    problems = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"import not allowed: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"import not allowed: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            problems.append(f"call not allowed: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            problems.append(f"attribute not allowed: .{node.attr}")
    return problems


def _write(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    code = args["code"]
    problems = static_check(code)
    if problems:
        return harness.ToolResult(text="Rejected by static check:\n" + "\n".join(problems), is_error=True)
    d = run_dir(ctx.run_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / SCRIPT).write_text(code, encoding="utf-8")
    ctx.state["code_version"] = ctx.state.get("code_version", 0) + 1
    ctx.state["smoke_passed"] = False
    return harness.ToolResult(text=f"Saved {SCRIPT} ({len(code.splitlines())} lines), version {ctx.state['code_version']}. "
                                   "Static check passed.")


def ensure_base_weights() -> Path:
    """The agent's script runs offline, so the server fetches the official yolo11n.pt once beforehand
    (on a clean clone it does not exist until the first built-in training)."""
    target = service.config.DATA_DIR / "weights" / "yolo11n.pt"
    if not target.exists():
        from ultralytics import YOLO

        target.parent.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        try:
            os.chdir(target.parent)  # ultralytics downloads the weights into the working directory
            YOLO("yolo11n.pt")
        finally:
            os.chdir(cwd)
    return target


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in ("ANTHROPIC", "KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env["COGNITIX_BASE_WEIGHTS"] = str(ensure_base_weights())
    env["YOLO_OFFLINE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _smoke_dataset(pid: str, dst: Path) -> Path:
    ds = _latest_dataset(pid)
    src = service.dataset_dir(pid, ds["version"])
    if dst.exists():
        shutil.rmtree(dst)
    for part, n in (("train", 8), ("val", 4)):
        (dst / "images" / part).mkdir(parents=True)
        (dst / "labels" / part).mkdir(parents=True)
        for img in sorted((src / "images" / part).glob("*.jpg"))[:n]:
            shutil.copyfile(img, dst / "images" / part / img.name)
            lab = src / "labels" / part / (img.stem + ".txt")
            shutil.copyfile(lab, dst / "labels" / part / lab.name)
    (dst / "data.yaml").write_text(f"path: {json.dumps(dst.resolve().as_posix())}\ntrain: images/train\n"
                                   f"val: images/val\nnames: {json.dumps(ds['stats']['classes'])}\n", encoding="utf-8")
    return dst / "data.yaml"


def _run_script(rid: str, data_yaml: Path, out: Path, epochs: int, imgsz: int, patience: int,
                timeout: int, log_name: str) -> tuple[int | None, str]:
    d = run_dir(rid)
    cmd = [sys.executable, "-I", SCRIPT, "--data", str(data_yaml), "--out", str(out), "--epochs", str(epochs),
           "--imgsz", str(imgsz), "--patience", str(patience)]
    log = d / log_name
    try:
        with log.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=d, env=_clean_env(), stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        code = None
    return code, log.read_text(encoding="utf-8", errors="replace")


def _smoke(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    from .ml import runtime

    attempts = ctx.state.get("smoke_attempts", 0)
    if attempts >= MAX_SMOKE_ATTEMPTS:
        return harness.ToolResult(text=f"No smoke attempts left ({MAX_SMOKE_ATTEMPTS} used). Call finish and report "
                                       "that the built-in trainer should be used.", is_error=True)
    if not (run_dir(ctx.run_id) / SCRIPT).exists():
        return harness.ToolResult(text="Write the script first.", is_error=True)
    ctx.state["smoke_attempts"] = attempts + 1
    d = run_dir(ctx.run_id)
    data_yaml = _smoke_dataset(ctx.project_id, d / "smoke_data")
    out = d / f"smoke_out_{attempts + 1}"
    code, log = _run_script(ctx.run_id, data_yaml, out, epochs=1, imgsz=320, patience=1,
                            timeout=SMOKE_TIMEOUT_S, log_name=f"smoke_{attempts + 1}.log")
    ctx.state["last_log"] = f"smoke_{attempts + 1}.log"
    tail = "\n".join(log.splitlines()[-40:])
    head = f"Smoke test {attempts + 1}/{MAX_SMOKE_ATTEMPTS}: 1 epoch, imgsz 320, 8 train + 4 val images.\n"
    if code is None:
        return harness.ToolResult(text=head + f"TIMEOUT after {SMOKE_TIMEOUT_S}s.\n{tail}", is_error=True)
    if code != 0:
        return harness.ToolResult(text=head + f"Exit code {code}.\n{tail}", is_error=True)
    try:
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        classes = _latest_dataset(ctx.project_id)["stats"]["classes"]
        det = runtime.Detector(result["onnx"], classes, imgsz=int(result["imgsz"]))
        img = cv2.imread(str(next((d / "smoke_data" / "images" / "val").glob("*.jpg"))))
        dets = det.detect(img)
        for k in ("map50", "map50_95", "precision", "recall"):
            float(result["metrics"][k])
    except Exception as e:  # noqa: BLE001 - every contract violation goes back to the agent
        return harness.ToolResult(text=head + f"Script exited 0 but the contract check failed: {type(e).__name__}: {e}\n"
                                              f"{tail}", is_error=True)
    ctx.state["smoke_passed"] = True
    return harness.ToolResult(text=head + f"PASSED. result.json OK, ONNX loads in the Cognitix runtime "
                                          f"({len(dets)} detections on a val frame after 1 epoch).\n"
                                          f"metrics: {result['metrics']}\n{tail[-1500:]}")


def _read_log(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    name = ctx.state.get("last_log")
    if not name:
        return harness.ToolResult(text="No log yet.", is_error=True)
    lines = (run_dir(ctx.run_id) / name).read_text(encoding="utf-8", errors="replace").splitlines()
    n = max(10, min(400, int(args["last_lines"])))
    return harness.ToolResult(text="\n".join(lines[-n:]))


def _request_approval(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    if not ctx.state.get("smoke_passed"):
        return harness.ToolResult(text="The current code has not passed a smoke test.", is_error=True)
    code = (run_dir(ctx.run_id) / SCRIPT).read_text(encoding="utf-8")
    ctx.state["plan"] = {"epochs": int(args["epochs"]), "imgsz": int(args["imgsz"]),
                         "patience": max(1, int(args["patience"])),
                         "max_hours": max(0.1, min(MAX_TRAIN_HOURS, float(args["max_hours"])))}
    return harness.ToolResult(text="Waiting for the human.", gate={
        "title": f"Approve full training with agent-written code (up to {args['epochs']} epochs, stops after "
                 f"{args['patience']} epochs without improvement, imgsz {args['imgsz']}, safety limit "
                 f"{args['max_hours']} h)",
        "detail": args["rationale"], "code": code, "path": SCRIPT})


def _start_full(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    decision = ctx.state.get("last_decision") or {}
    if not decision.get("approved"):
        return harness.ToolResult(text="Full training needs a human APPROVED decision first.", is_error=True)
    plan = ctx.state["plan"]
    job = jobs.start(ctx.project_id, "train_agent", {"run_id": ctx.run_id, **plan})
    return harness.ToolResult(text=f"Full training started as job {job['id']} with {plan}. It runs in the background; "
                                   "call finish now.")


def _finish(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    return harness.ToolResult(text="Done.", finish={"summary": args["summary"],
                                                     "smoke_attempts": ctx.state.get("smoke_attempts", 0),
                                                     "smoke_passed": bool(ctx.state.get("smoke_passed"))})


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TOOLS = [
    harness.Tool("inspect_dataset", "Dataset version, split sizes, data.yaml, image sizes, label samples, CPU info.",
                 _schema({}), _inspect),
    harness.Tool("read_interface", "The contract your script must satisfy plus the reference trainer source.",
                 _schema({}), _interface),
    harness.Tool("write_code", f"Save the full source of {SCRIPT} (replaces the previous version). Statically checked.",
                 _schema({"code": {"type": "string"}}), _write),
    harness.Tool("run_smoke_test", "Run the script for 1 epoch on 8+4 images at imgsz 320, then check result.json and "
                                   "load the ONNX in the Cognitix runtime. Limited attempts.", _schema({}), _smoke),
    harness.Tool("read_log", "Read the last lines of the latest run log.",
                 _schema({"last_lines": {"type": "integer"}}), _read_log),
    harness.Tool("request_approval", "Ask the human to approve the code and the full-run plan.",
                 _schema({"epochs": {"type": "integer"}, "imgsz": {"type": "integer"},
                          "patience": {"type": "integer"}, "max_hours": {"type": "number"},
                          "rationale": {"type": "string"}}), _request_approval),
    harness.Tool("start_full_training", "Start the approved full training run in the background.", _schema({}),
                 _start_full),
    harness.Tool("finish", "End with a short summary for the human.", _schema({"summary": {"type": "string"}}), _finish),
]


@harness.register("ml_engineer")
def make(pid: str, params: dict) -> tuple[harness.AgentSpec, str]:
    if service.task_of(service.get_project(pid)["spec"]) == "classification":
        raise ValueError("Classification projects train ResNet18 in Train; the ML engineer writes detector scripts.")
    _latest_dataset(pid)  # raises ValueError without a dataset version
    spec = harness.AgentSpec(name="ml_engineer", system=SYSTEM, tools=TOOLS, effort="xhigh", max_steps=30,
                             budget_usd=25.0, max_tokens=64000,
                             goal="Write, smoke-test and hand over a YOLO training + ONNX export script")
    p = service.get_project(pid)
    first = (f"Project task: {p['prompt']}\nClasses: {[o['name'] for o in (p['spec'] or {}).get('objects', [])]}\n"
             "The full run trains until validation stops improving (early stopping), not for a fixed time. "
             "Build, test and hand over the training script.")
    return spec, first


@jobs.register("train_agent")
def _job_train_agent(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    rid = params["run_id"]
    ds = _latest_dataset(pid)
    data_yaml = service.dataset_dir(pid, ds["version"]) / "data.yaml"
    out = run_dir(rid) / "full_out"
    max_hours = float(params.get("max_hours") or MAX_TRAIN_HOURS)
    patience = int(params.get("patience") or 25)
    ctx.progress(0, 1, f"Agent-written training: until validation stops improving (safety limit {max_hours:g} h)")
    code, log = _run_script(rid, data_yaml, out, epochs=int(params["epochs"]), imgsz=int(params["imgsz"]),
                            patience=patience, timeout=int(max_hours * 3600 + 600), log_name="full.log")
    if code != 0:
        raise RuntimeError(f"Agent training failed (exit {code}): " + "\n".join(log.splitlines()[-8:]))
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    classes = [o["name"] for o in (service.get_project(pid)["spec"] or {}).get("objects", [])]
    meta = {**result, "dataset_version": ds["version"], "classes": classes, "base_weights": "yolo11n.pt",
            "ultralytics_version": "agent script", "trained_by": "ml_engineer agent", "agent_run": rid,
            "max_hours": max_hours, "patience": patience, "engineer_plan": None}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               db.new_id("run"), pid, "train", db.dumps(meta), db.now())
    harness._log(rid, "system", f"Full training finished: metrics {result['metrics']}")
    ctx.progress(1, 1, "Done")
    return {"metrics": result["metrics"], "epochs": result["epochs"], "duration_s": result["duration_s"]}

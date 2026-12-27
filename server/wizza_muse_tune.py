"""Measured, reversible Muse drafter selection for a fixed target and KV window."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

import wizza_autotune as tune
from wizza_decode_tune import _write
from wizza_dflash_match import compatible

get = tune._get_arg
put = tune._set_arg


def alternate(plan, root, report):
    """Build the other route before Dense qualification so draft tensor types are checked."""
    cfg = copy.deepcopy(plan)
    args = cfg["args"]
    ctx = int(cfg["max_context"])
    target = tune.inspect_gguf_spec(root / get(args, "-m"))
    path = get(args, "-md") or cfg["muse_auto_draft"]
    draft = tune.inspect_gguf_spec(root / path)
    if not compatible(target, draft) or (draft.context_length and ctx > draft.context_length):
        return
    mode = get(args, "--spec-type")
    if mode == "draft-dflash2" and get(args, "-md"):
        tune._strip_draft_args(args)
        put(args, "--spec-draft-sampling", None)
        put(args, "--spec-ngram-mod-n-match", "16")
        cfg.pop("muse_resident", None)
        cfg["drafter_label"] = "Muse · ngram-mod"
        return cfg
    if mode != "ngram-mod" or get(args, "-md"):
        return
    devices = [report.hardware.device(i) for i in (report.primary_gpu_index, *report.multi_gpu_indices)]
    kv = get(args, "-ctk")
    if not all(devices) or not kv or kv != get(args, "-ctv") or cfg.get("muse_cpu_prefix") or get(args, "-ot"):
        return
    # Admit a *trial*, never a permanent override, in the conservative solver's
    # reserve. Include both KV pools and the native feature capture buffer.
    ub = int(get(args, "-ub"))
    # Bound only the disposable DFlash2 microbatch. The ngram hardware plan
    # may prefill in larger chunks, including target-only installations.
    ub = min(ub, 256)
    if ctx != int(get(args, "-c")):
        return
    need = (target.total_gib - target.token_embd_gib + draft.total_gib
            + tune.estimate_kv_gib(target, ctx, kv, draft_spec=draft, draft_kv_type=kv)
            + tune._compute_workspace_gib(ub, True, len(devices)))
    room = sum(tune._compute_gpu_usable_vram(g, []) for g in devices) - need
    capture = ub * len(draft.draft_layers) * target.embedding_length * 4 / (1 << 30)
    if room < .10 * len(devices) + capture or ub < draft.draft_block_size:
        return
    # Limit transient tap storage to 1/8 of spare VRAM in 64-token tiles.
    # Recheck answers after a batch change (target reductions can differ).
    budget = int(ub * room / (8 * capture))
    ub = min(ub, max(draft.draft_block_size, (budget // 64) * 64))
    for flag in ("-fitt", "-lm", "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min",
                 "--spec-ngram-mod-n-max"):
        put(args, flag, None)
    settings = {"-fit": "off", "-ngl": "99", "-ot": r"token_embd\.weight=CPU",
                "-b": str(ub), "-ub": str(ub), "-md": path, "-ngld": "99",
                "-ctkd": kv, "-ctvd": kv, "--spec-type": "draft-dflash2",
                "--spec-draft-sampling": "probabilistic",
                "--spec-draft-n-max": str(draft.draft_block_size - 1),
                "--spec-draft-n-ubatch": str(draft.draft_block_size)}
    if report.hardware.ram_avail_gib > (target.total_gib + draft.total_gib) * 1.25:
        settings["--load-mode"] = "none"
    for flag in ("-t", "-tb"):
        settings[flag] = str(min(8, int(get(args, flag, "8"))))
    for flag, val in settings.items():
        put(args, flag, val)
    cfg.update(muse_resident=True, drafter_label="Muse · DFlash2")
    return cfg


def _gpu(g):
    # Use the physical identity after CUDA visibility remapping.
    out = subprocess.check_output(["nvidia-smi", "-i", g.uuid or str(g.index),
        "--query-gpu=driver_version,memory.free", "--format=csv,noheader,nounits"],
        timeout=5, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    driver, free = out.strip().split(",")
    return driver, int(free)


def _post(worker, endpoint, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{worker.internal_port}/{endpoint}",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with worker._opener.open(req, timeout=90) as r:
        return json.load(r)


# Complete known-answer requests, plus fixed-length synthetic throughput probes.
GUARDS = (
    ('Ticket: "I was charged twice for invoice 135." Return only one label from billing, shipping, security, feedback.', "billing"),
    ("Return just the integer result of 15 + 23.", "38"),
    ("Reply with only the largest integer in [15, 3, 8, -41].", "15"),
)
CHECKS = (
    ("Return only the result of 43 + 28.", "71"),
    ("Return just the output of Python print('orbit'[::-1]).", "tibro"),
    ("Copy just the identifier from this record: id=K17-Z9, value=84.", "K17-Z9"),
    ("Reply with only the smallest integer in [8, -6, 1, -4].", "-6"),
    ("ตอบเป็นตัวเลขเท่านั้น 7 คูณ 8 เท่ากับเท่าไร", "56"),
)


def reserve(devices):
    return min(_gpu(g)[1] for g in devices)


def _sample(worker, prompt, n, counts=None):
    r = _post(worker, "completion", dict(prompt=prompt, n_predict=n, ignore_eos=True,
                                         temperature=0, seed=42, cache_prompt=False))
    t = r["timings"]
    if t["predicted_n"] != n or r.get("truncated"):
        raise ValueError("incomplete calibration")
    if counts is not None:
        counts.append((int(t.get("draft_n_accepted") or 0), int(t.get("draft_n") or 0)))
    return [t[k] for k in ("predicted_n", "predicted_ms", "prompt_n", "prompt_ms")]


CODE = "def merge_sorted(left, right):\n    result = []\n    while"


TTL_PROMPT = ("Explain to a junior Python engineer how to build a thread-safe LRU cache with a TTL per key. "
              "Include a concrete example of the expiry boundary, a short code example, and two common bugs. "
              "Write about 220 words.")


def ttl_guard(text):
    """Conservative structural check only. Never execute a generated snippet."""
    import ast
    import re
    block = re.search(r"\x60{3}python\s*\n(.*?)\x60{3}", text, re.S)
    if not block or len(block[1]) > 16384:
        return False
    try:
        tree = ast.parse(block[1])
    except (SyntaxError, ValueError, RecursionError):
        return False
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        methods = {n.name:n for n in cls.body if isinstance(n, ast.FunctionDef)}
        if not {"get", "__init__"} <= methods.keys() or not ({"set", "put"} & methods.keys()):
            continue
        attrs = [n for n in ast.walk(cls) if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "self"]
        fields = {n.attr for n in attrs if isinstance(n.ctx, ast.Store)}
        if any(n.attr not in fields and n.attr not in methods for n in attrs):
            continue
        for branch in ast.walk(methods["get"]):
            if not isinstance(branch, ast.If) or not isinstance(branch.test, ast.Compare):
                continue
            expr = branch.test
            if len(expr.ops) != 1 or not isinstance(expr.comparators[0], ast.Name):
                continue
            if not expr.comparators[0].id.lower().startswith(("expir", "deadline")):
                continue
            hit = any(isinstance(n, ast.Return) and isinstance(n.value, ast.Name)
                      for stmt in branch.body for n in ast.walk(stmt))
            return isinstance(expr.ops[0], ast.Lt if hit else ast.GtE)
    return False


def _code_probe(worker, cfg):
    # Reuse the native template prefix as in chat. Only the boolean and timings are cached.
    r = _post(worker, "v1/chat/completions", dict(
        messages=[{"role": "user", "content": TTL_PROMPT}, {"role":"assistant", "content":"\n"}],
        max_tokens=cfg["max_context"], chat_template_kwargs={"reasoning_effort":"low"},
        reasoning_budget=0, temperature=0, seed=42, cache_prompt=True))
    choice = r["choices"][0]
    t = r["timings"]
    return dict(ok=choice["finish_reason"] == "stop" and ttl_guard(choice["message"]["content"] or ""),
                tokens=t["predicted_n"], ms=t["predicted_ms"])



def measure(cfg, devices, log):
    from wizza_engine import WizzaLlamaCppBridge
    worker = WizzaLlamaCppBridge(cfg, log)
    start = time.monotonic()
    try:
        worker._start_once(120)
        boot = time.monotonic() - start
        free = reserve(devices)
        passed = []
        for prompt, answer in CHECKS + GUARDS:
            msgs = [{"role": "user", "content": prompt}]
            if cfg.get("direct_answer_prefill") and prompt.isascii():
                msgs.append({"role": "assistant", "content": "\n"})
            r = _post(worker, "v1/chat/completions", dict(messages=msgs, max_tokens=cfg["max_context"],
                chat_template_kwargs={"reasoning_effort": "low"}, reasoning_budget=0,
                temperature=0, seed=42, cache_prompt=False))["choices"][0]
            passed.append(r["finish_reason"] == "stop" and (r["message"]["content"] or "").strip() == answer)
        code = _code_probe(worker, cfg) if cfg.get("muse_compare_mixed") else None
        samples, counts = [], []
        count = min(448, cfg["max_context"] // 32)
        for prompt, n in [(CODE, 96),
                          ('Write an array of 50 sensor readings with sequential IDs and increasing voltages. Output JSON only.\n[{"id":1,"voltage":1.2},{"id":2,"voltage":1.3},{"id":3,"voltage":', 96),
                          ("Explain why the ocean has tides and how the Moon affects them.\n", 96),
                          ("Logs\n" + "".join(f"line {i} value {i*31} pending\n" for i in range(count)), 32)]:
            samples.append(_sample(worker, prompt, n, counts))
            free = min(free, reserve(devices))
        offered = sum(n for _,n in counts)
        acceptance = sum(n for n,_ in counts) / offered if offered else 0
        return dict(checks=passed[:len(CHECKS)], extra=passed[len(CHECKS):], samples=samples,
                    free=free, boot=boot, acceptance=acceptance, draft_counts=counts, code=code)
    finally:
        worker.stop()
        if worker._log_thr:
            worker._log_thr.join(timeout=2)



def _score(row):
    checks, samples = row["checks"], row["samples"]
    if (len(checks) != len(CHECKS) or any(type(x) is not bool for x in checks)
            or len(samples) != 4 or type(row["free"]) is not int
            or not 0 < row["boot"] < 180):
        raise ValueError("invalid trial")
    for sample, size in zip(samples, (96, 96, 96, 32)):
        if (len(sample) != 4 or sample[0] != size or
                not all(type(x) in (int, float) and 0 < x < 1e7 for x in sample)):
            raise ValueError("invalid timing")
    elapsed = sum(t[1] + t[3] for t in samples[:-1])
    rate = 1000 * sum(t[0]-1 for t in samples[:-1]) / sum(t[1] for t in samples[:-1])
    return rate, elapsed, samples[-1][3] / samples[-1][2]


def decide(base, alt, ctx):
    """Short winner and switch threshold in cold input tokens. Units are ms."""
    a, ta, pa = _score(base)
    b, tb, pb = _score(alt)
    if (alt["free"] < 160 or sum(alt["checks"]) < 4
            or any(x and not y for x, y in zip(base["checks"], alt["checks"]))
            or any(x[2] != y[2] for x, y in zip(base["samples"], alt["samples"]))):
        return False, None
    wins = sum(y[1] < x[1] for x, y in zip(base["samples"][:-1], alt["samples"][:-1]))
    faster = b >= 1.08*a and tb <= .95*ta and wins >= 2
    # A long fresh input can cost more to prefill than the time saved in decode.
    # Pay for a full restart plus margin and a representative short response.
    slow, fast = (alt, base) if faster else (base, alt)
    diff = (pb-pa) if faster else (pa-pb)
    if diff <= min(pa, pb)*.08:
        return faster, None
    saving = max(0, fast["samples"][-1][1] - slow["samples"][-1][1])
    threshold = max(2048, math.ceil((fast["boot"]*1250 + saving*8) / diff))
    # A measured short winner with slower prefill is only qualified up to
    # the tested prefix length. Stay on the original plan beyond that range.
    if faster:
        threshold = min(threshold, alt["samples"][-1][2])
    return faster, threshold if threshold < ctx else None


def _fingerprint(root, hw, devices, plans):
    identities = []
    for gpu in devices:
        driver, free = _gpu(gpu)
        identities.append((gpu.uuid, gpu.index, gpu.cc, gpu.vram_total_mib, free//256, driver))
    def stamp(path):
        stat = path.stat()
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns
    paths = {Path(__file__), Path(__file__).with_name("wizza_engine.py"), Path(__file__).with_name("wizza_muse_builtin.py")}
    for cfg in plans:
        exe = root / cfg["exe"]
        paths.add(exe)
        for folder in {exe.parent, exe.parent.parent if exe.parent.name == "avx2" else exe.parent}:
            paths.update(p for p in folder.iterdir() if p.is_file() and (p.suffix == ".dll" or ".so" in p.name))
        for flag in ("-m", "-md"):
            path = get(cfg["args"], flag)
            if not path:
                continue
            file = root / path
            paths.add(file)
            if "-of-" in file.stem:
                paths.update(file.parent.glob("*-of-" + file.name.split("-of-")[-1]))
    info = [identities,
            hw.cpu_brand, hw.physical_cores, hw.logical_cores, hw.ram_total_gib,
            [(c["args"], c.get("env"), c.get("direct_answer_prefill")) for c in plans],
            {k:v for k,v in os.environ.items() if k.startswith(("WIZZA_MUSE_", "WIZZA_DENSE_", "GGML_", "CUDA_"))},
            sorted(map(stamp, paths))]
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def _qualified(candidate, baseline, root, report, notify):
    from wizza_dense_cache import prepare_dense
    cfg = prepare_dense(candidate, root, copy.deepcopy(report), notify)
    cfg["muse_elastic_kv"] = baseline.get("muse_elastic_kv", False)
    if (not cfg.get("native_dense_v2") or
            any(cfg.get(k) != baseline.get(k) for k in ("exe","cwd","lib_dirs","max_context","muse_context")) or
            any(get(cfg["args"], k) != get(baseline["args"], k)
                for k in ("-c", "-m", "-ctk", "-ctv", "-np", "-sm", "-mg", "-ts"))):
        return
    return cfg


def mixed_plan(plan, root, report, notify):
    """Keep the incumbent independent of the built-in file, even on a first boot."""
    import wizza_muse_builtin as builtin
    path = get(plan["args"], "-md") or plan.get("muse_auto_draft")
    source = root / path if path else None
    target = tune.inspect_gguf_spec(root / get(plan["args"], "-m"))
    candidate = builtin.resolve(root, source, notify)
    if not candidate or (source and source.resolve() == candidate.resolve()):
        return
    draft = tune.inspect_gguf_spec(candidate)
    ctx = int(plan["max_context"])
    if not compatible(target, draft) or (draft.context_length and ctx > draft.context_length):
        return
    cfg = copy.deepcopy(plan)
    cfg["muse_auto_draft"] = str(candidate)
    args = cfg["args"]
    if get(args, "-md"):
        if (get(args, "--spec-type") != "draft-dflash2" or
                int(get(args, "--spec-draft-n-ubatch", "0")) != draft.draft_block_size):
            return
        put(args, "-md", str(candidate))
    else:
        cfg = alternate(cfg, root, report)
        if not cfg:
            return
    cfg["muse_mixed"] = True
    return cfg


def _label(cfg):
    if cfg.get("muse_mixed"):
        return "DFlash2 Mixed IQ2_S"
    path = get(cfg["args"], "-md")
    return Path(path).stem if path else get(cfg["args"], "--spec-type", "target")


def mixed_wins(ref, mixed, *, original=True):
    a, ta, pa = _score(ref)
    b, tb, pb = _score(mixed)
    if (mixed["free"] < 160 or sum(mixed["checks"]) < 4 or
            any(x and not y for x, y in zip(ref["checks"], mixed["checks"])) or
            any(x[2] != y[2] for x, y in zip(ref["samples"], mixed["samples"])) or
            len(mixed["extra"]) != len(GUARDS) or sum(mixed["extra"]) < 2 or
            any(x and not y for x,y in zip(ref["extra"], mixed["extra"])) or
            mixed["code"]["ok"] is not True):
        return False
    # Avoid a speed win from a draft that has effectively stopped predicting.
    acc = mixed["acceptance"]
    if not .15 <= acc <= 1 or (original and acc < .90 * ref["acceptance"]):
        return False
    # Require the longer, naturally finished code task to hold its speed too.
    def code_rate(r):
        code = r["code"]
        if not (1 < code["tokens"] < 1e7 and 0 < code["ms"] < 1e7):
            raise ValueError("invalid code sample")
        return (code["tokens"] - 1) / code["ms"]
    return (code_rate(mixed) >= .98 * code_rate(ref) and b >= 1.08*a and tb <= .95*ta and
            sum(y[1] < x[1] for x,y in zip(ref["samples"][:3],mixed["samples"][:3])) >= 2
            and (not original or (pb <= 1.05*pa and mixed["samples"][-1][1] <= ref["samples"][-1][1]*1.05)))


def _cold_limit(short, cold, ctx):
    """A switch must pay for both reloads, plus a representative reply."""
    gap = _score(short)[2] - _score(cold)[2]
    if gap <= .08 * _score(cold)[2]:
        return None
    penalty = max(0, cold["samples"][-1][1] - short["samples"][-1][1]) * 8
    cost = (cold["boot"] + short["boot"]) * 1250 + penalty
    limit = max(2048, math.ceil(cost / gap))
    return limit if limit < ctx else None


def choose(plans, rows, ctx):
    if len(rows) != len(plans):
        raise ValueError("incomplete trials")
    has_mixed = plans[-1].get("muse_mixed")
    for row in rows:
        _score(row)
        if has_mixed and (len(row["extra"]) != len(GUARDS)
                or any(type(x) is not bool for x in row["extra"])
                or type(row["code"]["ok"]) is not bool
                or not 0 <= row["acceptance"] <= 1):
            raise ValueError("invalid Mixed trial")
    short, threshold = 0, None
    if len(plans) - int(bool(has_mixed)) == 2:
        winner, threshold = decide(rows[0], rows[1], ctx)
        short = int(winner)
    cold = 1 - short if threshold else short
    if has_mixed and all(mixed_wins(row, rows[-1], original=bool(get(cfg["args"], "-md")))
                         for cfg, row in zip(plans[:-1], rows[:-1])):
        # Keep a measured cold-input route when ngram prefill amortizes a reload.
        crossovers = [(_cold_limit(rows[-1], row, ctx), i)
                      for i, row in enumerate(rows[:-1])
                      if all(not passed or other for passed, other in zip(
                          rows[-1]["checks"] + rows[-1]["extra"], row["checks"] + row["extra"]))
                      and row["code"]["ok"] and row["free"] >= 160]
        cutoff, cold = min(((n, i) for n, i in crossovers if n), default=(None, 0))
        return len(plans)-1, cutoff, cold
    if threshold and has_mixed:
        threshold = _cold_limit(rows[short], rows[cold], ctx)
    return short, threshold, cold


def select(plan, baseline, root, report, notify=print):
    """Recreate every candidate locally. Never read worker arguments from cache."""
    if (plan.get("family") != "muse-glimmer" or not report.enabled or not baseline.get("native_dense_v2")
            or not (plan.get("muse_auto_draft") or plan.get("muse_builtin_trial"))
            or os.getenv("WIZZA_MUSE_DRAFT", "").strip()
            or os.getenv("WIZZA_MUSE_TUNE", "1") == "0"
            or os.getenv("WIZZA_MUSE_MODE", plan.get("muse_mode", "adaptive")).strip().lower() != "adaptive"
            or plan.get("max_context", 0) < 1024):
        return
    try:
        plans = [baseline]
        if plan.get("muse_auto_draft"):
            alt = alternate(plan, root, report)
            if alt:
                other = _qualified(alt, baseline, root, report, notify)
                if other:
                    plans.append(other)
        if os.getenv("WIZZA_MUSE_MIXED", "1") != "0":
            try:
                candidate = mixed_plan(plan, root, report, notify)
                if candidate:
                    if len(plans) == 2 and get(plans[1]["args"], "-md"):
                        # Compare drafts at the same microbatch as the original
                        # trial. Batch-dependent reductions can change answers.
                        for flag in ("-b", "-ub"):
                            put(candidate["args"], flag, get(plans[1]["args"], flag))
                    mixed = _qualified(candidate, baseline, root, report, notify)
                    if mixed:
                        mixed["drafter_label"] = "Muse · Dense v2 · DFlash2 Mixed IQ2_S"
                        plans.append(mixed)
            except Exception as exc:
                notify(f"Muse Mixed IQ2_S bypassed ({exc})")
        if len(plans) < 2:
            return
        devices = [report.hardware.device(i) for i in (report.primary_gpu_index, *report.multi_gpu_indices)]
        if plans[-1].get("muse_mixed"):
            plans = [dict(c, muse_compare_mixed=True) for c in plans]
        count = len(plans)
        key = _fingerprint(root, report.hardware, devices, plans)
        path = root / "cache/muse" / ("pair-" + key + ".json")
        try:
            record = json.loads(path.read_bytes())
            if record["key"] != key or not 0 <= time.time() - record["at"] < 7*86400:
                raise ValueError("expired")
            rows = record["trials"]
            result = choose(plans, rows, plan["max_context"])
            source = "cache"
        except (OSError, TypeError, KeyError, ValueError, OverflowError, IndexError):
            rows = []
            with tempfile.TemporaryDirectory(dir=path.parent if path.parent.is_dir() else None) as tmp:
                for i, cfg in enumerate(plans):
                    notify(f"Muse AutoTune {i+1}/{len(plans)} · {_label(cfg)} · synthetic probes")
                    try:
                        trial = measure(cfg, devices, Path(tmp) / f"{i}.log")
                        _score(trial)
                    except Exception as exc:
                        if not cfg.get("muse_mixed"):
                            raise
                        notify(f"Muse Mixed IQ2_S trial unavailable ({exc})")
                        plans.pop()
                        break
                    rows.append(trial)
            result = choose(plans, rows, plan["max_context"])
            source = "measured"
            if len(plans) == count:
                _write(path, dict(key=key, at=time.time(), trials=rows))
        short, threshold, cold = result
        msg = ", ".join(f"{_label(c)} {_score(r)[0]:.1f} tok/s ({sum(r['checks'])}/5)"
                        for c,r in zip(plans,rows))
        notify(f"Muse AutoTune · {source} · {msg} · selected {_label(plans[short])} · cold crossover {threshold or 'none'}")
        if short or threshold:
            return Policy(plans, short, threshold, path, devices, rows, cold=cold)
    except Exception as exc:
        notify(f"Muse AutoTune retained hardware plan ({type(exc).__name__}: {exc})")



class Policy:
    def __init__(self, plans, short, threshold, path, devices, rows=None, cold=None):
        self.plans = plans
        self.short = self.active = short
        self.cold = 1 - short if cold is None else cold
        self.threshold = threshold
        self.path = path
        self.devices = devices
        self.rows = rows

    def invalidate(self):
        self.threshold = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass

    def check_loaded(self, worker):
        if self.active and reserve(self.devices) < 160:
            raise RuntimeError("Muse AutoTune VRAM reserve exhausted")

        # WDDM can page a newly loaded worker even if its calibration was fast.
        # Recheck a fixed task before serving. A miss restores the original plan.
        if self.active and self.rows and self.active == self.short:
            code_ms = min(r["samples"][0][1] for i, r in enumerate(self.rows)
                          if i != self.active and not (self.plans and self.plans[i].get("muse_mixed")))
            if self.rows[self.active]["samples"][0][1] < code_ms and _sample(worker, CODE, 96)[1] >= code_ms:
                raise RuntimeError("Muse reload lost the measured decode advantage")

    def before_request(self, worker, body, messages):
        if not self.threshold:
            return
        # Don't discard a warm prefix when appending to an ongoing chat.
        if any(m.get("role") in ("assistant", "tool") for m in messages):
            return
        if self.active == self.short and len(body) + 512 < self.threshold:
            return
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{worker.internal_port}/v1/chat/completions/input_tokens",
                data=body, headers={"Content-Type":"application/json"})
            with worker._opener.open(req, timeout=10) as r:
                n = json.load(r)["input_tokens"]
            if type(n) is not int or n <= 0 or n >= worker.max_context:
                return
        except (KeyError, OSError, TypeError, ValueError):
            return
        if n >= self.threshold:
            wanted = self.cold
        elif n <= self.threshold//3:
            wanted = self.short
        else:
            return
        if wanted == self.active:
            return
        print(f"[wizza] Muse AutoTune · {n} input tokens · switching to {_label(self.plans[wanted])}", flush=True)
        try:
            worker._reload_muse(self.plans[wanted])
            self.active = wanted
            self.check_loaded(worker)
            # Recreate the native template prefix lost on worker replacement.
            # Never replay conversation text or add tokens to the user's request.
            _post(worker, "v1/chat/completions", dict(
                messages=[{"role": "user", "content": "Hello"}], max_tokens=1,
                chat_template_kwargs={"reasoning_effort": "low"}, temperature=0, seed=42,
                cache_prompt=True))
        except Exception:
            self.invalidate()
            worker._reload_muse(self.plans[0])
            self.active = 0
            print("[wizza] Muse AutoTune · restored hardware plan", flush=True)

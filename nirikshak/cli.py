"""nirikshak CLI.

  nirikshak run --source SRC [--serve 8000] [--save-dir out/] [--max N]
  nirikshak station                               the whole station on one phone: opens the dashboard with its camera
  nirikshak tune-station --source DIR             find how vision and Llama should share this phone's cores
  nirikshak soak --source DIR                     45-minute run: speed, heat and battery, minute by minute
  nirikshak golden --source SRC --sheets DIR      learn the good boards from camera photos of the A sheets
  nirikshak run --source SRC --sheets DIR         inspect printed sheets with corner markers under a camera
  nirikshak calibrate --good DIR --defect DIR [--out calibration.json]
  nirikshak demo [--n 60]                 synthetic parts, no dataset needed
  nirikshak tune-llm [--mock] [--budget 12]
  nirikshak advise --event '{...}'        one advisory call (tests the Llama runner)
  nirikshak ask 'how many boards were rejected today?'
  nirikshak eval-advisor [--variants rules,policy,llm_bare,llm_context,llm_agent,llm_explain]
  nirikshak validate --root PCBData       per-class, unseen-board and bad-input report
  nirikshak bench deeppcb --root PCBData [--train]  |  bench mvtec --category DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from .gate import fit
from .pipeline import Config, Inspector, annotate
from .source import IMG_EXT, frames


def _scores(cfg: Config, folder: str) -> list[float]:
    from .localize import localize
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)
    return [localize(cv2.imread(str(p)), cfg.localize).score for p in files]


def cmd_calibrate(a: argparse.Namespace, cfg: Config) -> None:
    good, bad = _scores(cfg, a.good), _scores(cfg, a.defect)
    cal = fit(good, bad, a.escape_target, a.false_reject_target)
    cal.save(a.out)
    print(json.dumps({"t_pass": round(cal.t_pass, 3), "t_reject": round(cal.t_reject, 3), **cal.report}, indent=2))


def _pairs(insp: Inspector, folder: str, limit: int | None):
    """DeepPCB layout: NAME_test.jpg is inspected against its own golden NAME_temp.jpg (reference mode)."""
    n = 0
    for t in sorted(Path(folder).rglob("*_test.*")):
        tmp = t.with_name(t.name.replace("_test", "_temp"))
        img, gold = cv2.imread(str(t), cv2.IMREAD_COLOR), cv2.imread(str(tmp), cv2.IMREAD_GRAYSCALE)
        insp.template = gold  # an unreadable image or missing golden is escalated by the inspector, not skipped
        yield t.name, img
        n += 1
        if limit is not None and n >= limit:
            return


def _sheets(insp: Inspector, a: argparse.Namespace, live, station=None):
    """Camera photos of marked sheets -> (name, board image, problem, ms), one per placement for a live source."""
    from .rectify import Rectifier, golden_path, outline, placements
    rect, folder = Rectifier(), Path(a.source).is_dir()
    ms: list[float] = [0.0]

    def timed(photo):
        t = time.perf_counter()
        v = rect(photo)
        ms[0] = (time.perf_counter() - t) * 1e3
        return v

    # A live camera is sampled a few times a second and may wait at an empty table for ever; --max counts judgements.
    src = station.photos() if station else frames(a.source, a.max if folder else None, a.fps if folder or a.fps else 4.0)
    views = ((timed(p), p, name) for name, p in src) if folder else (
        (v, p, "") if ready else (v, p, None) for v, p, ready in placements(
            src, timed, keep=station.settled if station else None))
    n, prev = 0, None
    for v, photo, name in views:
        before, prev = prev, v
        if station and (name is None or station.mode == "teach"):
            if name is None:
                station.saw(v)
            else:
                station.teach(v)
        if name is None or (station and station.mode == "teach"):
            if live and not station and photo is not None and not (v.img is not None and n):
                live.set(cv2.imencode(".jpg", outline(photo, v))[1].tobytes())
            continue
        n += 1
        if station:
            station.board = v.board
            insp.same_as = station.same_piece(v)
        gold = golden_path(a.sheets, v.board) if v.img is not None else None
        insp.template = cv2.imread(str(gold), cv2.IMREAD_GRAYSCALE) if gold and gold.exists() else None
        # A live board stood still for two frames: the first one is a free second opinion.
        insp.second = before.img if before and not folder and before.sheet == v.sheet else None
        yield f"{v.name} {name or f'#{n}'}", v.img, v.problem, {"rectify": ms[0]}
        if station:
            station.judged(v, insp.same_as or insp.last_row)
        if not folder and a.max is not None and n >= a.max:
            return


def cmd_golden(a: argparse.Namespace, cfg: Config) -> int:
    from .rectify import Rectifier, placements
    from .station import teach
    out, folder = Path(a.sheets), Path(a.source).is_dir()
    rect, saved = Rectifier(), set()
    src = frames(a.source, None, None if folder else 4.0)
    views = ((rect(p), p, True) for _, p in src) if folder else placements(src, rect)
    print("Show each A (good) sheet to the camera, one at a time. Ctrl+C when done.")
    try:
        for v, _, ready in views:
            if not ready:
                continue
            ok, text = teach(v, out)
            print(text, flush=True)
            if ok:
                saved.add(v.board)
                if a.boards and len(saved) >= a.boards:
                    break
    except KeyboardInterrupt:
        pass
    print(f"golden boards in {out}: {sorted(saved)}")
    return len(saved)


def cmd_run(a: argparse.Namespace, cfg: Config) -> dict:
    insp = Inspector(cfg, advise=not a.no_advise)
    live = station = shots = None
    if a.source == "phone":
        if not (a.serve and a.sheets):
            raise SystemExit("--source phone needs --serve PORT and --sheets DIR (or use: nirikshak station)")
        from .station import Station
        station = Station(a.sheets)
        if getattr(a, "layers", None):
            from .stack import Stack
            station.stack = Stack(insp.store, a.layers, cfg.product.name)
        if insp.advisor:
            insp.advisor.warm()
    if a.serve:
        from .agent.ask import LogAssistant
        from .server import LiveState, serve
        live = LiveState()
        if cfg.db != ":memory:":
            from .shots import Shots
            shots = Shots(Path(cfg.db).with_suffix("").as_posix() + "_shots")
        serve(insp.store, live, port=a.serve, trend_window=cfg.trend_window,
              assistant=LogAssistant(insp.store, insp.advisor.a.runner if insp.advisor else None), station=station, shots=shots)
        print(f"dashboard: http://localhost:{a.serve}")
    save = Path(a.save_dir) if a.save_dir else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    lat: list[float] = []
    loop: list[float] = []
    stages: dict[str, list[float]] = {}
    rows: list[str] = []
    t0 = t_prev = time.perf_counter()
    sheets = getattr(a, "sheets", None)
    waits = bool(sheets) and not Path(a.source).is_dir()  # paced by a person's hands: loop time and fps mean nothing
    if sheets:
        items = _until_stopped(_sheets(insp, a, live, station))
    else:
        items = ((n, i, "", None) for n, i in (_pairs(insp, a.source, a.max) if a.pairs else frames(a.source, a.max, a.fps)))
    for name, img, problem, pre in items:
        res = insp.inspect(img, name, problem, pre)
        if shots:
            shots.save(res.row_id, img)
        if station:
            top = res.regions[0] if res.regions else None
            where = station.stack.record(station.board, res.decision, res.mode != "invalid", res.row_id) if station.stack else ""
            held = station.stack is not None and station.stack.held
            text = {"PASS": "Good board"}.get(res.decision) or res.reason or (f"{top.label}, {top.severity}" if top else "Ask a person")
            station.say("held" if held else res.decision, where if held else (f"{where}. " if where else "") + text)
        counts[res.decision] = counts.get(res.decision, 0) + 1
        lat.append(res.timings_ms["total"])
        if save or (live and not station):      # the station page shows the camera itself
            vis = annotate(img, res)
            if live and not station:
                live.set(cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            if save and res.decision != "PASS":
                cv2.imwrite(str(save / (Path(name).stem + f"_{res.decision}.jpg")), vis)
        if not a.quiet:
            top = res.regions[0] if res.regions else None
            print(f"{name:40s} {res.decision:8s} score={res.score:6.1f} p={res.p_defect:.2f} "
                  f"{(top.label + '/' + top.severity) if top else res.reason:24s} {res.timings_ms['total']:.0f}ms"
                  + (f" ({', '.join(f'{k} {v:.0f}' for k, v in res.timings_ms.items() if k != 'total')})" if station else ""))
        for k, v in res.timings_ms.items():
            stages.setdefault(k, []).append(v)
        now = time.perf_counter()
        loop.append(round((now - t_prev) * 1e3, 1))
        t_prev = now
        rows.append(f"{now - t0:.2f},{name},{res.decision},{lat[-1]},{loop[-1]}")
    wall = time.perf_counter() - t0  # before waiting for the background advisor
    if a.serve and a.hold and insp.advisor:
        insp.advisor.drain()  # keep Llama loaded for questions on the dashboard
    else:
        insp.close()
    lat.sort()
    loop.sort()

    def pct(v: list[float], q: float) -> float | None:
        return v[int(q * (len(v) - 1))] if v else None

    summary = {"frames": len(lat), "decisions": counts,
               "latency_ms_p50": pct(lat, 0.5), "latency_ms_p95": pct(lat, 0.95),   # inspection only
               "loop_ms_p50": pct(loop, 0.5), "loop_ms_p95": pct(loop, 0.95),       # + read, log, draw, dashboard
               "loop_ms_max": pct(loop, 1.0),
               # Far above the median means the OS paused or throttled the process, not that the board was hard.
               "stalled": sum(v > 5 * pct(loop, 0.5) for v in loop), "stalled_s": round(sum(
                   v for v in loop if v > 5 * pct(loop, 0.5)) / 1e3, 1),
               "stage_ms_p50": {k: pct(sorted(v), 0.5) for k, v in stages.items()},
               "fps": round(len(lat) / wall, 2) if lat else None}
    if waits:
        for k in ("loop_ms_p50", "loop_ms_p95", "loop_ms_max", "stalled", "stalled_s", "fps"):
            summary.pop(k)
    if a.csv:
        Path(a.csv).write_text("t_s,frame,decision,inspect_ms,loop_ms\n" + "\n".join(rows) + "\n")
    print(json.dumps(summary))
    if a.serve and a.hold:
        print("serving; Ctrl+C to stop")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    return summary


def _until_stopped(it):
    try:
        yield from it
    except KeyboardInterrupt:
        print("stopping")


def cmd_station(a: argparse.Namespace, cfg: Config) -> dict | None:
    """One-tap start. If it is already running, only the page is opened."""
    import shutil
    import socket
    import subprocess
    import threading
    url = f"http://localhost:{a.port}"

    def up() -> bool:
        with socket.socket() as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", a.port)) == 0

    def open_page() -> None:
        for _ in range(120):
            if up():
                break
            time.sleep(0.5)
        if not a.no_open and shutil.which("termux-open-url"):
            subprocess.run(["termux-open-url", url], check=False)

    if up():
        print(f"already running: {url}")
        open_page()
        return None
    threading.Thread(target=open_page, daemon=True).start()
    return cmd_run(argparse.Namespace(source="phone", pairs=False, sheets=a.sheets, serve=a.port, hold=False, save_dir=None, max=a.max,
                                      fps=None, csv=None, no_advise=a.no_advise, quiet=False, layers=a.layers), cfg)


def cmd_demo(a: argparse.Namespace, cfg: Config) -> None:
    from .synth import write_set
    root = Path(a.dir)
    cal_items = write_set(root / "calib", n=a.n, seed=1, defect_rate=0.5)
    (root / "calib_good").mkdir(exist_ok=True)
    (root / "calib_defect").mkdir(exist_ok=True)
    for p, d in cal_items:
        p.rename(root / ("calib_good" if d == "none" else "calib_defect") / p.name)
    (root / "calib").rmdir()
    cfg.calibration = str(root / "calibration.json")
    cmd_calibrate(argparse.Namespace(good=str(root / "calib_good"), defect=str(root / "calib_defect"),
                                     out=cfg.calibration, escape_target=0.02, false_reject_target=0.01), cfg)
    items = write_set(root / "line", n=a.n, seed=2, defect_rate=0.3)
    cfg.db = str(root / "demo.db")
    Path(cfg.db).unlink(missing_ok=True)
    s = cmd_run(argparse.Namespace(source=str(root / "line"), serve=a.serve, save_dir=str(root / "flagged"),
                                   max=None, fps=None, csv=None, no_advise=False, quiet=True, hold=a.serve is not None), cfg)
    truth = {p.name: d for p, d in items}
    from .store import Store
    rows = Store(cfg.db).recent(10_000)
    esc = sum(1 for r in rows if r["decision"] == "PASS" and truth[r["frame"]] != "none")
    fr = sum(1 for r in rows if r["decision"] == "REJECT" and truth[r["frame"]] == "none")
    print(json.dumps({"escapes": esc, "false_rejects": fr, "defective": sum(d != "none" for d in truth.values()),
                      "good": sum(d == "none" for d in truth.values()), **s}))


def cmd_tune(a: argparse.Namespace, cfg: Config) -> None:
    from anvil.objective import Objective

    from .llm_tune import RealEvaluator, load_golden, mock_evaluator, search
    obj = Objective(accuracy_floor=a.quality_floor, w_latency=1.0, w_memory=0.5, size_budget_mb=a.size_budget_mb)
    ev = mock_evaluator if a.mock else RealEvaluator(load_golden(a.golden), cfg.runner, Path(a.out_dir))
    r = search(ev, obj, budget=a.budget)
    Path(a.report).write_text(json.dumps(r, indent=2))
    print(json.dumps({k: r[k] for k in ("best", "best_metrics", "feasible", "evaluations", "grid_size")}, indent=2))


def _load_pairs(folder: str) -> list[tuple]:
    pairs = []
    for t in sorted(Path(folder).rglob("*_test.*")):
        img, gold = cv2.imread(str(t)), cv2.imread(str(t.with_name(t.name.replace("_test", "_temp"))), cv2.IMREAD_GRAYSCALE)
        if img is not None and gold is not None:
            pairs.append((img, gold))
    if not pairs:
        raise SystemExit(f"no *_test / *_temp image pairs in {folder}")
    return pairs


def cmd_soak(a: argparse.Namespace, cfg: Config) -> None:
    """Long run: does the station keep its speed when the phone gets warm? One line and one CSV row a minute."""
    from .station_tune import Setting, StationProbe, battery
    if cfg.runner.mode != "server":
        raise SystemExit('soak needs the resident Llama: set [runner] mode = "server"')
    s = Setting() if a.default_setting else Setting(cfg.runtime.vision_threads or Setting.vision_threads, cfg.runtime.vision_cores,
                                                    cfg.runner.threads, cfg.runner.cores, cfg.runtime.pause_llm)
    pairs, rows, t0 = _load_pairs(a.source), [], time.time()
    probe = StationProbe(cfg, pairs, max(len(pairs), round(60 / a.period)), a.period)
    print(f"{a.minutes:g} min, a board every {a.period:g} s, Llama writing all the time. {s}")
    bat = battery()
    if not bat:
        print("no heat data: on a phone, install the Termux:API app and run `pkg install termux-api` to log heat and current")
    g = probe.windows(s)
    try:
        for m in g:
            bat, mins = battery(), (time.time() - t0) / 60
            rows.append({"min": round(mins, 1), "vision_ms": round(m.vision_ms, 1), "vision_p95": round(m.vision_p95, 1),
                         "advice_s": round(m.advice_s, 2), "same_decisions": m.same, "boards": m.boards,
                         **{k: bat.get(k) for k in ("temp_c", "level", "plugged", "current_ma", "throttled")}})
            print(f"{mins:5.1f} min  {m.vision_ms:6.1f} ms  p95 {m.vision_p95:6.1f}  advice {m.advice_s:4.1f} s  "
                  f"{'same decisions' if m.same else 'DECISIONS CHANGED'}  {bat.get('temp_c', '?')} C  "
                  + (f"throttled {bat['throttled']}" if "throttled" in bat else f"{bat.get('level', '?')}%"), flush=True)
            if mins >= a.minutes:
                break
    except KeyboardInterrupt:
        print("stopping")
    finally:
        g.close()
    if not rows:
        return
    with open(a.csv, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n" + "".join(",".join(str(v) for v in r.values()) + "\n" for r in rows))
    k = max(1, len(rows) // 9)          # first and last ninth: 5 of 45 min
    first, last = (sum(r["vision_ms"] for r in x) / k for x in (rows[:k], rows[-k:]))
    print(json.dumps({"minutes": rows[-1]["min"], "boards": sum(r["boards"] for r in rows), "vision_ms_first": round(first, 1),
                      "vision_ms_last": round(last, 1), "drift": round(last / first - 1, 3),
                      "worst_p95": max(r["vision_p95"] for r in rows),
                      "same_decisions": all(r["same_decisions"] for r in rows), "csv": a.csv}))


def cmd_tune_station(a: argparse.Namespace, cfg: Config) -> None:
    from .cores import clusters
    from .station_tune import Setting, StationProbe, all_settings, confirm, describe, search, to_toml
    if cfg.runner.mode != "server":
        raise SystemExit('tune-station needs the resident Llama: set [runner] mode = "server"')
    pairs = _load_pairs(a.source)
    cores, n = clusters(), len(all_settings()) if a.all else a.budget
    print(f"cores: big {cores['big']}, little {cores['little']}; {n} of {len(all_settings())} settings, "
          f"roughly {(n + n // 6 + 6 + 2 * a.pairs) * (a.boards * 0.5 + 10) / 60:.0f} min. Keep the screen on and other apps closed.")
    probe = StationProbe(cfg, pairs, a.boards)
    r = {"cores": cores, **search(probe, n, a.advice_limit, log=lambda s: print(s, flush=True))}
    if r["best"]:
        best = Setting(**r["best"])
        if best != Setting():
            print("checking the winner against the default, in turn...", flush=True)
            r["confirm"] = confirm(probe, best, pairs=a.pairs)
            print(json.dumps(r["confirm"], indent=2))
        print(f"\nbest: {describe(best)}\n\n{to_toml(best)}")
    else:
        print("no setting met the limits")
    Path(a.report).write_text(json.dumps(r, indent=1) + "\n")
    print(f"\nall measurements: {a.report}")


def cmd_advise(a: argparse.Namespace, cfg: Config) -> None:
    from .agent.assistant import AssistantConfig, QCAssistant
    from .agent.runner import LlamaRunner
    from .store import Store
    asst = QCAssistant(Store(cfg.db if a.use_db else ":memory:"), LlamaRunner(cfg.runner),
                       cfg=AssistantConfig(variant=cfg.advisor_variant, max_tool_rounds=cfg.max_tool_rounds))
    print(json.dumps(asst.advise(json.loads(a.event)), indent=2))


def cmd_ask(a: argparse.Namespace, cfg: Config) -> None:
    from .agent.ask import LogAssistant
    from .agent.runner import LlamaRunner
    from .store import Store
    runner = LlamaRunner(cfg.runner)
    r = LogAssistant(Store(cfg.db), runner).ask(a.question)
    runner.close()
    print(json.dumps(r, indent=2) if a.json else r["answer"])


def cmd_eval_advisor(a: argparse.Namespace, cfg: Config) -> None:
    from .agent.evaluate import evaluate, load_cases
    from .agent.runner import LlamaRunner
    cases, out = load_cases(a.golden), []
    for v in a.variants.split(","):
        r = evaluate(cases, v, LlamaRunner(cfg.runner), max_tool_rounds=cfg.max_tool_rounds)
        out.append(r)
        print(json.dumps({k: r[k] for k in r if k not in ("failures", "fallbacks", "texts")}))
    if a.report:
        Path(a.report).write_text(json.dumps(out, indent=2))


def cmd_bench(a: argparse.Namespace, cfg: Config) -> None:
    from . import bench
    if a.dataset == "deeppcb":
        if a.train:
            print(json.dumps(bench.train_deeppcb(a.root, a.model, cfg.reference)))
        r = bench.bench_deeppcb(a.root, a.model, a.limit, cfg.reference)
    else:
        r = bench.bench_mvtec(a.root, {"auto": cfg.localize})
    if a.report:
        Path(a.report).write_text(json.dumps(r, indent=2))
    print(bench.to_markdown(r))


def cmd_validate(a: argparse.Namespace, cfg: Config) -> None:
    from . import validate
    r = validate.run(a.root, a.model, cfg, limit=a.limit)
    if a.report:
        Path(a.report).write_text(json.dumps(r, indent=2))
    md = validate.to_markdown(r)
    if a.markdown:
        Path(a.markdown).write_text(md + "\n", encoding="utf-8")
    print(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nirikshak")
    ap.add_argument("--config", default=None, help="TOML config (see configs/default.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--source", required=True)
    r.add_argument("--pairs", action="store_true", help="source is a DeepPCB folder: *_test.jpg vs its *_temp.jpg golden")
    r.add_argument("--sheets", help="folder with golden boards saved by `nirikshak golden`; the source shows marked sheets")
    r.add_argument("--serve", type=int, default=None)
    r.add_argument("--hold", action="store_true", help="keep dashboard up after the source ends")
    r.add_argument("--save-dir")
    r.add_argument("--max", type=int)
    r.add_argument("--fps", type=float)
    r.add_argument("--csv", help="write one timing row per board")
    r.add_argument("--no-advise", action="store_true")
    r.add_argument("--quiet", action="store_true")

    st = sub.add_parser("station")
    st.add_argument("--sheets", default="products/sheets")
    st.add_argument("--port", type=int, default=8000)
    st.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")],
                    help="multilayer board, checked layer by layer before pressing: board numbers in order, e.g. 0,1,2,3")
    st.add_argument("--max", type=int, help="stop after this many judgements")
    st.add_argument("--no-advise", action="store_true")
    st.add_argument("--no-open", action="store_true", help="do not open the browser")

    g = sub.add_parser("golden")
    g.add_argument("--source", required=True, help="camera index, http snapshot URL, video, or a folder of photos")
    g.add_argument("--sheets", required=True, help="folder to save the golden boards in")
    g.add_argument("--boards", type=int, help="stop after this many boards")

    c = sub.add_parser("calibrate")
    c.add_argument("--good", required=True)
    c.add_argument("--defect", required=True)
    c.add_argument("--out", default="calibration.json")
    c.add_argument("--escape-target", type=float, default=0.02)
    c.add_argument("--false-reject-target", type=float, default=0.01)

    d = sub.add_parser("demo")
    d.add_argument("--n", type=int, default=60)
    d.add_argument("--dir", default="demo_out")
    d.add_argument("--serve", type=int, default=None)

    t = sub.add_parser("tune-llm")
    t.add_argument("--mock", action="store_true")
    t.add_argument("--budget", type=int, default=12)
    t.add_argument("--quality-floor", type=float, default=0.9)
    t.add_argument("--size-budget-mb", type=float, default=1200.0)
    t.add_argument("--golden", default="data/golden_advice.jsonl")
    t.add_argument("--out-dir", default="models/llm")
    t.add_argument("--report", default="tune_report.json")

    ts = sub.add_parser("tune-station")
    ts.add_argument("--source", required=True, help="folder with *_test / *_temp image pairs")
    ts.add_argument("--budget", type=int, default=20, help="settings to measure")
    ts.add_argument("--all", action="store_true", help="measure every setting, to check the search")
    ts.add_argument("--advice-limit", type=float, default=4.0, help="longest acceptable mean time per explanation, seconds")
    ts.add_argument("--boards", type=int, default=24, help="boards per measurement")
    ts.add_argument("--pairs", type=int, default=5, help="final default/winner comparisons")
    ts.add_argument("--report", default="tune_station.json")

    so = sub.add_parser("soak")
    so.add_argument("--source", required=True, help="folder with *_test / *_temp image pairs")
    so.add_argument("--minutes", type=float, default=45)
    so.add_argument("--period", type=float, default=2.0, help="seconds between boards")
    so.add_argument("--default-setting", action="store_true", help="use the untuned setting, for comparison")
    so.add_argument("--csv", default="soak.csv")

    v = sub.add_parser("advise")
    v.add_argument("--event", required=True)
    v.add_argument("--use-db", action="store_true", help="use the line's inspection log for history")

    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--json", action="store_true", help="also show how the question was understood")

    e = sub.add_parser("eval-advisor")
    e.add_argument("--variants", default="rules,policy,llm_bare,llm_context,llm_agent,llm_explain")
    e.add_argument("--golden", default="data/golden_advice.jsonl")
    e.add_argument("--report", default="advisor_eval.json")

    b = sub.add_parser("bench")
    b.add_argument("dataset", choices=["deeppcb", "mvtec"])
    b.add_argument("--root", required=True, help="DeepPCB/PCBData or an MVTec category folder")
    b.add_argument("--model", default="models/deeppcb_ref")
    b.add_argument("--train", action="store_true")
    b.add_argument("--limit", type=int)
    b.add_argument("--report")

    w = sub.add_parser("validate")
    w.add_argument("--root", required=True, help="DeepPCB/PCBData")
    w.add_argument("--model", default="models/deeppcb_ref")
    w.add_argument("--limit", type=int, help="first N images per split (smoke test)")
    w.add_argument("--report")
    w.add_argument("--markdown")

    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    {"run": cmd_run, "station": cmd_station, "golden": cmd_golden,
     "calibrate": cmd_calibrate, "demo": cmd_demo, "tune-llm": cmd_tune, "tune-station": cmd_tune_station, "soak": cmd_soak,
     "advise": cmd_advise, "ask": cmd_ask,
     "eval-advisor": cmd_eval_advisor, "bench": cmd_bench, "validate": cmd_validate}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())

"""Command line: `sound-detector <command> [-c config.yaml]`."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time

from . import SAMPLE_RATE, __version__
from . import config as config_mod

DEFAULT_CONFIG = "/etc/sound-detector/config.yaml"


def _store(cfg):
    from .store import ClipStore

    c = cfg["collection"]
    return ClipStore(cfg["data_dir"], c["max_clips_per_hour"], c["max_disk_mb"], cfg.get("categories"))


def cmd_run(cfg, args):
    from .app import App
    from .web import Server

    app = App(cfg)
    server = Server(cfg, app.store, app)
    if cfg["web"]["enabled"]:
        threading.Thread(target=server.serve().serve_forever, daemon=True).start()
    server.start_auto_training()

    def bye(*_):
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    app.run()
    app.stop()


def cmd_ui(cfg, args):
    """The labeling UI alone, without listening to the stream."""
    from .web import Server

    Server(cfg, _store(cfg)).serve().serve_forever()


def cmd_train(cfg, args):
    from .classifier import load_targets
    from .train import options, rescore, train
    from .yamnet import YamNet

    yam = YamNet(cfg["yamnet_model"])
    store = _store(cfg)
    report = train(store, yam, args.target, cfg["data_dir"], **options(cfg),
                   activate="always" if args.always else "if_better")
    act = report["activation"]
    print(("\nThe new model is active: " if act["activated"] else "\nThe active model stays; the new one is kept in "
           "the Models list, and is NOT used: ") + act["reason"])
    print(f"\n{'label':<16}{'clips':>6}{'mean':>7}{'max':>7}{'above':>7}")
    for row in report["categories"]:
        print(f"{row['label']:<16}{row['clips']:>6}{row['mean_score']:>7.2f}{row['max_score']:>7.2f}"
              f"{row['above_threshold']:>7}")
    rule = report["threshold_rule"]
    print(f"\nthreshold {report['threshold']}: " + ", ".join(f"{k} {v}" for k, v in rule.items()))
    targets = sorted(set(cfg["detection"]["targets"]) | {args.target})
    from .suggest import Suggester, train_suggester

    train_suggester(store, yam, cfg["data_dir"], C=float(cfg["training"]["C"]))
    rescore(store, yam, load_targets(cfg["data_dir"], targets, yam.sha256),
            suggester=Suggester.load(cfg["data_dir"], yam.sha256))
    print("\nA running service picks the new model up within 10 seconds.")


def cmd_score(cfg, args):
    """Score one clip with the active model and every previous one: would an older model have caught it?"""
    from .train import score_with_every_model
    from .yamnet import YamNet

    store = _store(cfg)
    meta = store.get(args.clip)
    rows = score_with_every_model(store, YamNet(cfg["yamnet_model"]), cfg["data_dir"], args.target, args.clip)
    print(f"clip {args.clip}: label {meta.get('label') or 'none'}, {meta['duration']} s, "
          f"peak {meta.get('peak_dbfs')} dBFS\n")
    print(f"{'model':<24}{'trained':<21}{'score':>7}{'alarm at':>10}{'maybe at':>10}  verdict")
    for r in rows:
        name = "active" if r["active"] else r["id"].removeprefix(f"{args.target}-")
        note = f"trained on this clip as {r['trained_on']}: not a fair test" if r["trained_on"] else "never saw it"
        print(f"{name:<24}{r['trained_at'][:19]:<21}{r['score']:>7.3f}{r['threshold']:>10.2f}"
              f"{r['maybe_threshold']:>10.2f}  {r['verdict'].upper():<6} ({note})")


def cmd_import(cfg, args):
    from .web import Server

    server = Server(cfg, _store(cfg))
    for path in args.files:
        with open(path, "rb") as fh:
            res = server.import_audio(fh.read(), path, args.label, not args.whole)
        print(f"{path}: {res['saved']} clip(s)")


def cmd_check(cfg, args):
    """Print the stream's level once a second, to choose collection.min_dbfs."""
    import numpy as np

    from .audio import LiveSource
    from .events import Segmenter, rms_dbfs

    seg = Segmenter.from_config(cfg["collection"])
    src = LiveSource(config_mod.stream_url(cfg["source"]), cfg["source"]["stall_timeout"], 2, loop=False)
    end = time.time() + args.seconds
    buf = []
    for chunk in src:
        if chunk is None:
            print("stream ended or failed (see the log above)")
            break
        for ev in seg.feed(chunk):
            print(f"  event: peak {ev.peak_dbfs} dBFS over a {ev.background_dbfs} dBFS background, "
                  f"{(ev.end - ev.start) / SAMPLE_RATE:.1f}s")
        buf.append(chunk)
        if sum(map(len, buf)) >= SAMPLE_RATE:
            x = np.concatenate(buf)
            buf = []
            bg = f"{seg.background:6.1f}" if seg.background is not None else "   n/a"
            peak = 20 * np.log10(max(1, int(np.abs(x.astype(np.int32)).max())) / 32768)
            print(f"level {rms_dbfs(x):6.1f} dBFS   background {bg} dBFS   peak {peak:6.1f} dBFS")
        if time.time() > end:
            src.stop()
            break


def cmd_download_model(cfg, args):
    from .yamnet import download_model

    download_model(cfg["yamnet_model"])
    print(f"saved {cfg['yamnet_model']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="sound-detector", description=__doc__)
    p.add_argument("-c", "--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="listen, collect clips, detect, publish; serves the UI")
    sub.add_parser("ui", help="serve the labeling UI only")
    t = sub.add_parser("train", help="train a model for one label")
    t.add_argument("--target", default=config_mod.KNOCK)
    t.add_argument("--always", action="store_true", help="activate the new model even if it is not better")
    sc = sub.add_parser("score", help="score one clip with the active model and every previous one")
    sc.add_argument("clip", help="clip id, e.g. front_door_audio-20261217-122902-305")
    sc.add_argument("--target", default=config_mod.KNOCK)
    i = sub.add_parser("import", help="import audio/video files as clips")
    i.add_argument("files", nargs="+")
    i.add_argument("--label", default=None)
    i.add_argument("--whole", action="store_true", help="keep each file as one clip (max 30 s)")
    c = sub.add_parser("check", help="print the stream's levels, to tune collection.min_dbfs")
    c.add_argument("--seconds", type=int, default=60)
    sub.add_parser("download-model", help="download the pinned YAMNet model")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from . import logbuffer

    logbuffer.install()
    path = args.config if os.path.exists(args.config) or args.config != DEFAULT_CONFIG else None
    cfg = config_mod.load(path)
    cfg["_config_path"] = path
    {"run": cmd_run, "ui": cmd_ui, "train": cmd_train, "score": cmd_score, "import": cmd_import, "check": cmd_check,
     "download-model": cmd_download_model}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()

"""``askim-atlas`` command line interface.

Subcommands
-----------
  ingest-labeler   labeler community ingestion (e.g. @mods.ver.ooo simcluster/simfriends)
  ingest-ego       personal handle ego-network ingestion
  analyze          dataset.npz -> static web/bundle.json
  demo             offline synthetic simcluster + simfriends + bath demo bundle
  serve            serve the zero-backend static viewer over local HTTP
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
from pathlib import Path

from . import __version__
from .export import analyze_dataset, validate_bundle, write_bundle
from .ingest import ingest_ego, ingest_labeler, load_dataset, save_dataset
from .synthetic import build_clique_bridge_dataset, build_simcluster_poc_synthetic


def _cmd_ingest_labeler(args):
    dataset = ingest_labeler(
        labeler=args.labeler,
        visible_labels=args.visible_label,
        shell_labels=args.shell_label or [],
        hours=args.hours,
        as_of=args.as_of,
        max_bath=args.max_bath,
    )
    out = save_dataset(args.out, dataset)
    print(f"visible={len(dataset['visible_dids'])} bath={len(dataset['bath_dids'])} "
          f"shell={int(dataset['bath_is_shell'].sum())} -> {out}")
    return 0


def _cmd_ingest_ego(args):
    dataset = ingest_ego(
        handle=args.handle,
        max_visible=args.max_visible,
        hours=args.hours,
        min_bath_shared=args.min_bath_shared,
        max_bath=args.max_bath,
    )
    out = save_dataset(args.out, dataset)
    print(f"visible={len(dataset['visible_dids'])} bath={len(dataset['bath_dids'])} "
          f"focal_index={dataset['focal_index']} -> {out}")
    return 0


def _cmd_analyze(args):
    dataset = load_dataset(args.dataset)
    bundle = analyze_dataset(dataset, beta=args.beta)
    validate_bundle(bundle)
    size = write_bundle(bundle, args.out)
    print(f"bundle -> {args.out} ({size} bytes, n_visible={len(bundle['nodes'])}, beta={args.beta})")
    return 0


def _cmd_demo(args):
    dataset = build_simcluster_poc_synthetic(seed=args.seed)
    bundle = analyze_dataset(dataset, beta=args.beta)
    validate_bundle(bundle)
    size = write_bundle(bundle, args.out)
    meta = bundle["meta"]
    print(f"demo bundle -> {args.out} ({size} bytes): "
          f"n_visible={meta['n_visible']} n_bath={meta['n_bath']} "
          f"R_endo={meta['endogenous_coherence_ratio']} "
          f"critical_betas={bundle['annealing']['critical_betas']}")
    return 0


def _cmd_demo_cliques(args):
    dataset = build_clique_bridge_dataset()
    bundle = analyze_dataset(dataset, beta=args.beta)
    validate_bundle(bundle)
    size = write_bundle(bundle, args.out)
    meta = bundle["meta"]
    roles = [0, 0, 0, 0]
    for node in bundle["nodes"]:
        roles[int(node["role"])] += 1
    print(f"cliques demo bundle -> {args.out} ({size} bytes): "
          f"n_visible={meta['n_visible']} beta={args.beta} "
          f"critical_betas={bundle['annealing']['critical_betas']} "
          f"n_domains_by_beta={bundle['annealing']['n_domains_by_beta']} "
          f"roles={roles}")
    return 0


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # pragma: no cover - server logging only
        sys.stderr.write("[askim-atlas serve] " + (fmt % args) + "\n")


def _cmd_serve(args):
    directory = str(Path(args.dir).resolve())
    handler = functools.partial(_QuietHandler, directory=directory)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", int(args.port)), handler)
    print(f"askim-atlas viewer: http://127.0.0.1:{args.port}/index.html  (serving {directory})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="askim-atlas",
        description="Quenched & Kinetic Mean-Field Theory microscope for Bluesky / ATProto networks",
    )
    p.add_argument("--version", action="version", version=f"askim-atlas {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("ingest-labeler", help="ingest a labeler community into a dataset .npz")
    pl.add_argument("--labeler", required=True, help="labeler handle or DID (e.g. mods.ver.ooo)")
    pl.add_argument("--visible-label", required=True, action="append",
                    help="label value defining the visible system V (repeatable)")
    pl.add_argument("--shell-label", action="append", default=[],
                    help="label value defining the near-shell bath H_shell (repeatable)")
    pl.add_argument("--hours", type=float, default=168.0,
                    help="activity look-back window in hours (0 disables interaction ingestion)")
    pl.add_argument("--as-of", default=None, help="ISO timestamp cutoff for label replay")
    pl.add_argument("--max-bath", type=int, default=2000)
    pl.add_argument("--out", required=True, help="output .npz path")
    pl.set_defaults(func=_cmd_ingest_labeler)

    pe = sub.add_parser("ingest-ego", help="ingest a personal handle ego-network into a dataset .npz")
    pe.add_argument("--handle", required=True, help="Bluesky handle of the focal account")
    pe.add_argument("--max-visible", type=int, default=240)
    pe.add_argument("--hours", type=float, default=168.0)
    pe.add_argument("--min-bath-shared", type=int, default=3)
    pe.add_argument("--max-bath", type=int, default=2000)
    pe.add_argument("--out", required=True, help="output .npz path")
    pe.set_defaults(func=_cmd_ingest_ego)

    pa = sub.add_parser("analyze", help="analyze a dataset .npz into a static web bundle")
    pa.add_argument("--dataset", required=True)
    pa.add_argument("--beta", type=float, default=1.25)
    pa.add_argument("--out", required=True, help="output bundle.json path")
    pa.set_defaults(func=_cmd_analyze)

    pd = sub.add_parser("demo", help="build the offline synthetic simcluster demo bundle")
    pd.add_argument("--out", default="web/bundle.json")
    pd.add_argument("--beta", type=float, default=1.25)
    pd.add_argument("--seed", type=int, default=20261218)
    pd.set_defaults(func=_cmd_demo)

    pdc = sub.add_parser("demo-cliques",
                         help="build the 3-clique + 4-bridge benchmark bundle (web/demo_cliques.json)")
    pdc.add_argument("--out", default="web/demo_cliques.json")
    pdc.add_argument("--beta", type=float, default=1.25)
    pdc.set_defaults(func=_cmd_demo_cliques)

    ps = sub.add_parser("serve", help="serve the static viewer directory over local HTTP")
    ps.add_argument("--dir", default="web")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(func=_cmd_serve)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

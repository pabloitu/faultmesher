import argparse
import os
import sys

import faultmesher
from faultmesher import FaultSystem
from faultmesher.gmsh_backend import ALGORITHMS


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="faultmesher",
        description="Surface mesher for boundary-element fault models.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="mesh a FaultSystem from a YAML file")
    run.add_argument("config", help="path to YAML config")
    run.add_argument(
        "-o", "--out",
        help="output path. If omitted, writes <config_stem>.<format> next "
             "to the YAML. If a directory, writes <config_stem>.<format> "
             "inside it. If a filename, uses that name (format inferred "
             "from extension if present).",
    )
    run.add_argument("-f", "--format", default="vtu",
                     choices=("vtu", "msh", "vtk", "stl", "npz"),
                     help="output mesh format when not implied by -o "
                          "(default: vtu). 'npz' produces a "
                          "tectosaur-compatible archive.")
    run.add_argument("--algorithm", default="delaunay",
                     choices=sorted(ALGORITHMS),
                     help="gmsh 2D meshing algorithm")
    run.add_argument("--no-weld", action="store_true",
                     help="skip vertex welding between fault meshes")
    run.add_argument("--conform", action="store_true",
                     help="share nodes along fault intersections, also at depth")
    run.add_argument("--tip-tol", type=float, default=None,
                     help="with --conform, make tips within this distance of a fault end on it")
    run.add_argument("--proximity", type=float, default=None,
                     help="element size at most this times the distance to the nearest other fault")
    run.add_argument("--min-size", type=float, default=None, help="floor for --proximity (default cl/10)")
    run.add_argument("--report", action="store_true", help="print per-fault element quality")
    run.add_argument("--no-optimize", action="store_true",
                     help="skip the Netgen optimizer pass")
    run.add_argument("-q", "--quiet", action="store_true",
                     help="suppress progress output")

    spl = sub.add_parser("splines", help="fit a B-spline/NURBS surface to each fault of a YAML file")
    spl.add_argument("config", help="path to YAML config")
    spl.add_argument("-o", "--out", help="output .json or .npz (default <config_stem>_splines.json)")
    spl.add_argument("--kind", default="bspline", choices=("bspline", "nurbs"))
    spl.add_argument("--degree", type=int, default=None, help="default 3, or 1 (exact) for polyline traces")
    spl.add_argument("--n-ctrl", type=int, nargs="+", default=None,
                     help="control points per direction (one or two values); fewer smooth more")
    spl.add_argument("--frame", default=None, choices=("xy", "plane"),
                     help="fitting frame for gridded and point-cloud faults")
    spl.add_argument("--vtk", help="also write a tessellation of the trimmed surfaces (.vtp/.vtk)")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run_cmd(args)
    if args.cmd == "splines":
        return splines_cmd(args)


def run_cmd(args):
    if args.quiet:
        faultmesher.verbose = False

    if not os.path.isfile(args.config):
        sys.stderr.write(f"config not found: {args.config}\n")
        return 1
    try:
        sys_ = FaultSystem.from_yaml(args.config)
    except (ValueError, OSError) as e:
        sys.stderr.write(f"failed to load config: {e}\n")
        return 1

    out_path = resolve_out_path(args.config, args.out, args.format)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    surf = sys_.build_surface_mesh(
        algorithm=args.algorithm,
        optimize=not args.no_optimize,
        intersections="conform" if args.conform else "none" if args.no_weld else "weld",
        tip_tol=args.tip_tol,
        proximity=args.proximity,
        min_size=args.min_size,
    )
    surf.write(out_path)
    if args.report:
        print(f"  {'fault':20s}{'tris':>7s}{'min ang':>8s}{'<20deg':>8s}{'asp p95':>8s}{'asp max':>8s}"
              f"{'grading':>8s}{'gap min':>8s}")
        for nm, q in surf.quality().items():
            print(f"  {nm[:20]:20s}{q['n']:7d}{q['min_angle']:8.1f}{q['small']:8.1%}{q['aspect_p95']:8.2f}"
                  f"{q['aspect_max']:8.1f}{q['grading']:8.2f}{q['gap_min']:8.2f}")

    if not args.quiet:
        print(f"  wrote {out_path}: {surf.n_cells} tris, {surf.n_points} pts")
    return 0


def splines_cmd(args):
    from faultmesher import spline
    try:
        sys_ = FaultSystem.from_yaml(args.config)
    except (ValueError, OSError) as e:
        sys.stderr.write(f"failed to load config: {e}\n")
        return 1
    n = None if args.n_ctrl is None else (args.n_ctrl[0] if len(args.n_ctrl) == 1 else tuple(args.n_ctrl[:2]))
    surfs = sys_.to_splines(kind=args.kind, degree=args.degree, n_ctrl=n, frame=args.frame)
    stem = os.path.splitext(args.config)[0]
    out = args.out or f"{stem}_splines.json"
    spline.write(surfs, out)
    for s in surfs.values():
        e = s.err
        print(f"  {s.name}: {s.shape[0]}x{s.shape[1]} {args.kind}, degree ({s.p},{s.q}), "
              f"fit rms {e['rms']:.1f} m, p95 {e['p95']:.1f} m, max {e['max']:.1f} m")
    print(f"  wrote {out}")
    if args.vtk:
        import pyvista as pv
        mb = pv.merge([s.to_pyvista() for s in surfs.values()])
        mb.save(args.vtk)
        print(f"  wrote {args.vtk}")
    return 0


def resolve_out_path(config, out, fmt):
    """Decide where to write the mesh.

    Rules:
    - no -o: <config_stem>.<fmt> next to the config
    - -o is a directory (or ends with /): <config_stem>.<fmt> inside it
    - -o has a recognised extension: used verbatim
    - -o has no extension: treat as directory
    """
    stem = os.path.splitext(os.path.basename(config))[0]
    if out is None:
        return os.path.join(os.path.dirname(config) or ".", f"{stem}.{fmt}")

    looks_like_dir = (
        out.endswith(os.sep)
        or os.path.isdir(out)
        or os.path.splitext(out)[1] == ""
    )
    if looks_like_dir:
        return os.path.join(out, f"{stem}.{fmt}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
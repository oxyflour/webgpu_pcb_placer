"""Adapter from the browser design JSON to the official DREAMPlace Bookshelf flow."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
from pathlib import Path

SCALE = 100.0


def node_name(index: int) -> str:
    return f"fp_{index}"


def placed_size(fp: dict) -> tuple[float, float]:
    angle = math.radians(float(fp.get("rot", 0)))
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    return 2 * (c * float(fp["halfW"]) + s * float(fp["halfH"])), 2 * (s * float(fp["halfW"]) + c * float(fp["halfH"]))


def write_case(folder: Path, design: dict, layer: int, options: dict) -> tuple[Path, set[int]]:
    folder.mkdir(parents=True, exist_ok=True)
    fps, pads, nets, board = design["footprints"], design["pads"], design.get("nets", []), design["board"]
    own = {i for i, fp in enumerate(fps) if int(fp.get("layer", 1 if fp.get("side", 1) < 0 else 0)) == layer}
    if not own:
        raise ValueError(f"layer {layer} 没有 footprint")

    # Other layers are fixed terminals. This keeps cross-layer nets coupled
    # without introducing false density/overlap between physical layers.
    terminals = {i for i in range(len(fps)) if i not in own or fps[i].get("fixed")}
    names = [node_name(i) for i in range(len(fps))]
    with (folder / "pcb.nodes").open("w", encoding="ascii") as out:
        out.write("UCLA nodes 1.0\n\n")
        out.write(f"NumNodes : {len(fps)}\nNumTerminals : {len(terminals)}\n")
        for i, fp in enumerate(fps):
            placed_w, placed_h = placed_size(fp)
            width, height = placed_w * SCALE, placed_h * SCALE
            suffix = " terminal" if i in terminals else ""
            out.write(f"{names[i]} {width:.4f} {height:.4f}{suffix}\n")

    with (folder / "pcb.pl").open("w", encoding="ascii") as out:
        out.write("UCLA pl 1.0\n\n")
        for i, fp in enumerate(fps):
            placed_w, placed_h = placed_size(fp)
            x = (float(fp["x"]) - placed_w * .5 - board["minX"]) * SCALE
            y = (float(fp["y"]) - placed_h * .5 - board["minY"]) * SCALE
            suffix = " /FIXED" if i in terminals else ""
            out.write(f"{names[i]} {x:.4f} {y:.4f} : N{suffix}\n")

    active_nets = [net for net in nets if len(net.get("pads", [])) >= 2]
    pin_count = sum(len(net["pads"]) for net in active_nets)
    with (folder / "pcb.nets").open("w", encoding="ascii") as out:
        out.write("UCLA nets 1.0\n\n")
        out.write(f"NumNets : {len(active_nets)}\nNumPins : {pin_count}\n")
        for net_id, net in enumerate(active_nets):
            out.write(f"NetDegree : {len(net['pads'])} net_{net_id}\n")
            for pad_id in net["pads"]:
                pad = pads[pad_id]
                fp = fps[int(pad["parent"])]
                angle = math.radians(float(fp.get("rot", 0)))
                lx, ly = float(pad.get("lx", 0)), float(pad.get("ly", 0))
                px, py = math.cos(angle) * lx - math.sin(angle) * ly, math.sin(angle) * lx + math.cos(angle) * ly
                out.write(f"  {names[int(pad['parent'])]} I : {px*SCALE:.4f} {py*SCALE:.4f}\n")

    width = max(1.0, (board["maxX"] - board["minX"]) * SCALE)
    height = max(1.0, (board["maxY"] - board["minY"]) * SCALE)
    row_height = max(1.0, min(100.0, min(placed_size(f)[1] * SCALE for i, f in enumerate(fps) if i in own)))
    rows = max(1, math.ceil(height / row_height))
    with (folder / "pcb.scl").open("w", encoding="ascii") as out:
        out.write("UCLA scl 1.0\n\n")
        out.write(f"NumRows : {rows}\n")
        for row in range(rows):
            y = row * row_height
            out.write("CoreRow Horizontal\n")
            out.write(f"  Coordinate : {y:.4f}\n  Height : {row_height:.4f}\n  Sitewidth : 1\n  Sitespacing : 1\n  Siteorient : N\n  Sitesymmetry : Y\n")
            out.write(f"  SubrowOrigin : 0 NumSites : {math.ceil(width)}\nEnd\n")

    (folder / "pcb.wts").write_text("UCLA wts 1.0\n", encoding="ascii")
    (folder / "pcb.aux").write_text("RowBasedPlacement : pcb.nodes pcb.nets pcb.wts pcb.pl pcb.scl\n", encoding="ascii")
    params = {
        "aux_input": str(folder / "pcb.aux"),
        "gpu": int(bool(options.get("gpu", True))),
        "num_bins_x": int(options.get("num_bins_x", 128)),
        "num_bins_y": int(options.get("num_bins_y", 128)),
        "target_density": float(options.get("target_density", 0.75)),
        "global_place_flag": 1, "legalize_flag": int(bool(options.get("legalize", True))),
        "detailed_place_flag": int(bool(options.get("detailed_place", False))),
        "plot_flag": 0, "result_dir": str(folder / "results"),
        "global_place_stages": [{"optimizer": "nesterov", "learning_rate": 0.01, "iteration": int(options.get("iterations", 600)), "wirelength": "weighted_average", "Llambda_density_weight_iteration": 1, "Lsub_iteration": 1}],
    }
    params_path = folder / "params.json"
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return params_path, own


def run_layer(root: Path, work: Path, design: dict, layer: int, options: dict) -> tuple[list[dict], str]:
    folder = work / f"layer-{layer}"
    params, own = write_case(folder, design, layer, options)
    python = os.environ.get("DREAMPLACE_PYTHON", sys.executable)
    command = [python, str(root / "dreamplace" / "Placer.py"), str(params)]
    completed = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"layer {layer}: DREAMPlace failed ({completed.returncode})\n{completed.stdout[-6000:]}")
    candidates = list((folder / "results").rglob("*.gp.pl"))
    if not candidates:
        raise RuntimeError(f"layer {layer}: DREAMPlace did not create *.gp.pl")
    result = []
    for line in candidates[0].read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].startswith("fp_"):
            continue
        index = int(fields[0][3:])
        if index not in own:
            continue
        fp = design["footprints"][index]
        placed_w, placed_h = placed_size(fp)
        x = float(fields[1]) / SCALE + design["board"]["minX"] + placed_w * .5
        y = float(fields[2]) / SCALE + design["board"]["minY"] + placed_h * .5
        result.append({"id": index, "x": x, "y": y, "rotation": fp.get("rot", 0), "layer": layer})
    return result, completed.stdout[-4000:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.input).read_text(encoding="utf-8"))
    design, options = request["design"], request.get("options", {})
    root = Path(os.environ.get("DREAMPLACE_ROOT", "")).resolve()
    if not (root / "dreamplace" / "Placer.py").is_file():
        raise SystemExit("DREAMPLACE_ROOT must point to a built official DREAMPlace tree")
    layers = sorted({int(fp.get("layer", 1 if fp.get("side", 1) < 0 else 0)) for fp in design["footprints"]})
    work = Path(args.output).parent / "bookshelf"
    max_workers = max(1, min(len(layers), int(options.get("parallel_layers", 1))))
    placement, logs = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_layer, root, work, design, layer, options) for layer in layers]
        for future in futures:
            layer_result, log = future.result(); placement.extend(layer_result); logs.append(log)
    placement.sort(key=lambda item: item["id"])
    Path(args.output).write_text(json.dumps({"placement": placement, "layers": layers, "engine": "DREAMPlace"}, ensure_ascii=False), encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()

"""Diagnostic extension of Phase 9: how concentrated is the fast-vs-oracle error?

Phase 9 shows the budget benefit shrinking as the primitive count grows.  This
script measures the mechanism: the share of total RGB MSE carried by the
highest-error rays.  If the top 10 % of rays carry only ~20 % of the MSE, no
router can remove much with a 10 % budget, no matter how good its ranking is.

Output: ``results/tables/phase9_error_concentration.csv``
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import RAW, TABLES, build_render_config, load_config, write_table

from eggs_proto.camera import Camera
from eggs_proto.render_core import RayBatch, render_rays
from eggs_proto.scene_gen import phase3_target_scene

SHARES = (0.05, 0.10, 0.20, 0.30, 0.50)


def main() -> int:
    cfg = load_config("configs/exp09.yaml")
    render_cfg = build_render_config(cfg)
    rows: list[dict[str, float]] = []
    for n_prims, res, eval_rays in ((100, (64, 64), 1024), (500, (64, 64), 1024), (2000, (64, 64), 256)):
        for level in ("medium", "high"):
            for seed in (9000, 9137):
                camera = Camera(
                    position=np.zeros(3),
                    target=np.array([0.0, 0.0, 2.0]),
                    width=res[1],
                    height=res[0],
                    fov_deg=40.0,
                    near=0.05,
                    far=50.0,
                )
                scene = phase3_target_scene(n_prims, level, seed + (1000 if level == "high" else 0), camera)
                batch = RayBatch.from_rays(scene.rays, render_cfg)
                rng = np.random.default_rng(seed + 4242)
                idx = np.sort(rng.choice(batch.n_rays, size=min(eval_rays, batch.n_rays), replace=False))
                fast = render_rays(scene, batch.index(idx), "fast", render_cfg)
                oracle = render_rays(scene, batch.index(idx), "oracle", render_cfg)
                err2 = np.sum((fast.color.numpy() - oracle.color.numpy()) ** 2, axis=1)
                total = float(err2.sum())
                order = np.argsort(-err2)
                row = {
                    "n_primitives": n_prims,
                    "resolution": f"{res[0]}x{res[1]}",
                    "level": level,
                    "seed": seed,
                    "n_eval_rays": int(idx.size),
                    "mse_per_ray": total / idx.size,
                    "top_ray_share_of_mse": float(err2[order[0]] / total) if total > 0 else float("nan"),
                }
                for share in SHARES:
                    k = max(1, int(round(share * idx.size)))
                    row[f"mse_removed_by_top_{int(share*100)}pct"] = (
                        float(err2[order[:k]].sum() / total) if total > 0 else float("nan")
                    )
                rows.append(row)
                print(n_prims, level, seed, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)})
    write_table(rows, TABLES / "phase9_error_concentration.csv")
    df = pd.DataFrame(rows)
    summary = df.groupby(["n_primitives", "level"]).agg(
        {f"mse_removed_by_top_{int(s*100)}pct": "mean" for s in SHARES}
    ).reset_index()
    write_table(summary, TABLES / "phase9_error_concentration_summary.csv")
    print(summary.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

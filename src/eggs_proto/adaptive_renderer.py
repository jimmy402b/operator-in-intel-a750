"""Adaptive (overlap-aware) compositing.

Algorithm (per ray)
-------------------
1. Every primitive gets an *effective depth interval*: ``mu +- k_interval * beta``
   for volume Gaussians, the event depth for surfels.
2. Intervals that intersect become edges of an overlap graph.  Because the
   intervals are 1-D, connected components follow exactly from a sweep (sort by
   interval start, split wherever the next start lies beyond the running
   maximum end) - no matrix closure and no heuristics.
3. Components are composited in front-to-back order.  Low-risk components take
   the cheap EGGS-style path; components whose analytic swap bound exceeds
   ``cfg.risk_threshold`` are integrated *locally and exactly* over their own
   segment of the ray, while the rest of the ray only contributes prefix /
   suffix transmittance.
4. Volume mass that falls outside a component's segment (Gaussian tails) is
   added back analytically with the segment-boundary transmittance, keeping the
   truncation error far below the compositing bias under study.

Only rays with at least one risky component are reported as ``expensive``; the
expensive fraction is a first-class output of every experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .render_core import (
    ActiveSet,
    RayBatch,
    RenderConfig,
    _cumulative_front_to_back,
    _gather_items,
    _sort_by_depth,
    build_components,
    build_panels,
    cumulative_optical_depth,
    interval_optical_depth,
    panel_nodes,
    ray_risk,
    tail_above,
    tail_below,
    tail_moment_above,
    tail_moment_below,
)
from .types import Ray, Scene

INF = float("inf")


def _g(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather along dim 1 for 2-D or 3-D tensors."""
    if x.dim() == 3:
        return torch.gather(x, 1, idx[:, :, None].expand(-1, -1, x.shape[2]))
    return torch.gather(x, 1, idx)


def _sorted_items(aset: ActiveSet, cfg: RenderConfig, batch: RayBatch) -> dict[str, torch.Tensor]:
    near, far = batch.near[:, None], batch.far[:, None]
    items = {
        "mu": torch.cat([aset.mu_t, aset.surf["t"]], dim=1),
        "beta": torch.cat([aset.beta, torch.ones_like(aset.surf["t"])], dim=1),
        "amp": torch.cat([aset.amp, torch.zeros_like(aset.surf["t"])], dim=1),
        "emit": torch.cat([aset.color, torch.zeros_like(aset.surf["color"])], dim=1),
        "slo": torch.cat(
            [torch.clamp(aset.mu_t - cfg.k_sigma_support * aset.beta, min=near), aset.surf["t"]], dim=1
        ),
        "shi": torch.cat(
            [torch.clamp(aset.mu_t + cfg.k_sigma_support * aset.beta, max=far), aset.surf["t"]], dim=1
        ),
        "salpha": torch.cat([torch.zeros_like(aset.mu_t), aset.surf["alpha"]], dim=1),
        "scolor": torch.cat([torch.zeros_like(aset.color), aset.surf["color"]], dim=1),
        "snormal": torch.cat([torch.zeros_like(aset.color), aset.surf["normal"]], dim=1),
        "svalid": torch.cat([torch.zeros_like(aset.vol_valid), aset.surf["active"]], dim=1),
        "valid": aset.item_valid(),
        "is_surf": aset.item_is_surf(),
        "alpha": aset.item_alpha(),
        "color": aset.item_color(),
        "depth": aset.item_depth(batch.near),
        "normal": aset.item_normal(),
    }
    return items


def adaptive_core(aset: ActiveSet, batch: RayBatch, cfg: RenderConfig) -> dict[str, torch.Tensor]:
    r = batch.n_rays
    dev = batch.origin.device
    dtype = aset.mu_t.dtype
    n = aset.width
    k = aset.n_vol

    def empty_result() -> dict[str, torch.Tensor]:
        z1 = torch.zeros((r,), dtype=dtype, device=dev)
        z3 = torch.zeros((r, 3), dtype=dtype, device=dev)
        return {
            "color": z3,
            "depth": z1.clone(),
            "transmittance": z1 + 1.0,
            "weights_vol": torch.zeros((r, k), dtype=dtype, device=dev),
            "surface_weights": torch.zeros((r, aset.n_surf), dtype=dtype, device=dev),
            "normal": z3.clone(),
            "normal_mass": z1.clone(),
            "weight_sum": z1.clone(),
            "risk": z1.clone(),
            "n_samples": torch.zeros((r,), dtype=torch.long, device=dev),
            "n_components": torch.zeros((r,), dtype=torch.long, device=dev),
            "n_expensive_components": torch.zeros((r,), dtype=torch.long, device=dev),
            "expensive": torch.zeros((r,), dtype=torch.bool, device=dev),
        }

    if n == 0:
        return empty_result()

    items = _sorted_items(aset, cfg, batch)
    info = build_components(aset, batch, cfg)

    # fast-path prefix transmittance feeds the risk score
    order_d = _sort_by_depth(items["depth"], items["valid"])
    alpha_sorted = _g(items["alpha"], order_d)
    t_before_sorted, _ = _cumulative_front_to_back(alpha_sorted)
    t_before_slot = torch.zeros_like(t_before_sorted).scatter_(1, order_d, t_before_sorted)
    risk_ray, comp_risk_item, comp_overlap_item = ray_risk(
        aset, info, items["alpha"], items["color"], t_before_slot, cfg
    )
    comp_risk = torch.zeros((r, n), dtype=dtype, device=dev).scatter_reduce_(
        1,
        info.order.clamp(max=n - 1),
        torch.where(info.valid, comp_risk_item, torch.zeros_like(comp_risk_item)),
        reduce="amax",
    )
    comp_overlap = torch.zeros((r, n), dtype=dtype, device=dev).scatter_reduce_(
        1,
        info.order.clamp(max=n - 1),
        torch.where(info.valid, comp_overlap_item, torch.zeros_like(comp_overlap_item)),
        reduce="amax",
    )

    # members ordered by (component rank, centre depth); `seq` = sorted position -> item slot
    depth_key = torch.where(items["valid"], items["depth"], torch.full_like(items["depth"], 1e18))
    rank_d = torch.argsort(torch.argsort(depth_key, dim=1), dim=1)
    seq = torch.argsort(info.order.to(dtype) * 1e9 + rank_d.to(dtype), dim=1)
    sorted_items = {
        key: _g(value, seq) if value.dtype != torch.bool else _g(value.to(dtype), seq) > 0.5
        for key, value in items.items()
    }
    s_slot = seq

    cnt = torch.zeros((r, n), dtype=torch.long, device=dev).scatter_add_(
        1, info.order.clamp(max=n - 1), items["valid"].to(torch.long)
    )
    start = torch.cumsum(cnt, dim=1) - cnt

    n_components = info.n_components
    cmax = int(n_components.max().item())
    if cmax == 0:
        out = empty_result()
        out["risk"] = risk_ray
        return out

    # segment boundaries: halfway between neighbouring support windows
    sup_lo, sup_hi = info.comp_sup_lo, info.comp_sup_hi
    prev_hi = torch.cat([batch.near[:, None], sup_hi[:, :-1]], dim=1)
    next_lo = torch.cat([sup_lo[:, 1:], batch.far[:, None]], dim=1)
    ranks = torch.arange(n, device=dev)[None, :]
    is_first = ranks == 0
    is_last = ranks == (n_components - 1)[:, None]
    seg_lo = torch.where(is_first, batch.near[:, None], 0.5 * (prev_hi + sup_lo))
    seg_hi = torch.where(is_last, batch.far[:, None], 0.5 * (sup_hi + next_lo))
    seg_lo = torch.clamp(seg_lo, min=batch.near[:, None])
    seg_hi = torch.clamp(seg_hi, max=batch.far[:, None])
    degenerate = seg_hi <= seg_lo
    seg_lo = torch.where(degenerate, batch.near[:, None], seg_lo)
    seg_hi = torch.where(degenerate, batch.far[:, None], seg_hi)

    t_run = torch.ones((r,), dtype=dtype, device=dev)
    color_acc = torch.zeros((r, 3), dtype=dtype, device=dev)
    weight_sum = torch.zeros((r,), dtype=dtype, device=dev)
    depth_num = torch.zeros((r,), dtype=dtype, device=dev)
    weights_item = torch.zeros((r, n), dtype=dtype, device=dev)
    normal_sum = torch.zeros((r, 3), dtype=dtype, device=dev)
    n_samples = torch.zeros((r,), dtype=torch.long, device=dev)
    n_exp_comp = torch.zeros((r,), dtype=torch.long, device=dev)

    max_cheap = max(int(cfg.max_cheap_members), 1)
    debug = bool(getattr(cfg, "debug", False))

    for c in range(cmax):
        n_members = cnt[:, c]
        base = start[:, c]
        active_c = (n_members > 0) & (c < n_components)
        risky = (comp_risk[:, c] >= float(cfg.risk_threshold)) & (
            comp_overlap[:, c] >= float(cfg.overlap_threshold)
        )
        expensive = active_c & (risky | (n_members > max_cheap))
        n_exp_comp = n_exp_comp + (expensive & active_c).to(torch.long)

        # ------------------ cheap components: fast compositing ---------- #
        cheap = active_c & (~expensive)
        if cheap.any():
            mc = min(int(n_members.max().item()), max_cheap)
            for ri in range(mc):
                pos = (base + ri).clamp(max=n - 1)
                m = cheap & (ri < n_members)
                a_r = _g(sorted_items["alpha"], pos[:, None]).squeeze(1)
                col_r = _g(sorted_items["color"], pos[:, None]).squeeze(1)
                dep_r = _g(sorted_items["depth"], pos[:, None]).squeeze(1)
                nor_r = _g(sorted_items["normal"], pos[:, None]).squeeze(1)
                is_s = _g(sorted_items["is_surf"].to(dtype), pos[:, None]).squeeze(1) > 0.5
                slot_r = _g(s_slot, pos[:, None]).squeeze(1)
                w_r = torch.where(m, a_r * t_run, torch.zeros_like(a_r))
                color_acc = color_acc + w_r[:, None] * col_r
                weight_sum = weight_sum + w_r
                depth_num = depth_num + w_r * dep_r
                weights_item = weights_item.scatter_add_(1, slot_r[:, None], w_r[:, None])
                sw_r = w_r * is_s.to(dtype)
                normal_sum = normal_sum + sw_r[:, None] * nor_r
                t_run = torch.where(m, t_run * (1.0 - a_r), t_run)

        # ------------------ risky components: local exact integral ------ #
        if expensive.any():
            mc = max(int(n_members.max().item()), 1)
            pos = (base[:, None] + torch.arange(mc, device=dev)[None, :]).clamp(max=n - 1)
            mv = torch.arange(mc, device=dev)[None, :] < n_members[:, None]
            valid_m = mv & sorted_items["valid"].gather(1, pos)

            g_mu = _g(sorted_items["mu"], pos)
            g_beta = _g(sorted_items["beta"], pos)
            g_amp = _g(sorted_items["amp"], pos)
            g_emit = _g(sorted_items["emit"], pos)
            g_slo = _g(sorted_items["slo"], pos)
            g_shi = _g(sorted_items["shi"], pos)
            g_salpha = _g(sorted_items["salpha"], pos)
            g_svalid = valid_m & (_g(sorted_items["svalid"].to(dtype), pos) > 0.5)
            g_scolor = _g(sorted_items["scolor"], pos)
            g_snormal = _g(sorted_items["snormal"], pos)
            g_slot = _g(s_slot, pos)

            lo = seg_lo[:, c][:, None]
            hi = seg_hi[:, c][:, None]
            # non-risky rays get a degenerate (empty) segment: every term it
            # produces is masked out below, and using zeros instead of +-inf
            # keeps clamp()/quadrature finite so autograd never sees 0 * inf.
            lo_e = torch.where(expensive[:, None], lo, torch.zeros_like(lo))
            hi_e = torch.where(expensive[:, None], hi, torch.zeros_like(hi))

            # surfaces only contribute as delta events inside the segment
            g_st = torch.where(g_svalid & (g_mu >= lo_e) & (g_mu <= hi_e), g_mu, torch.full_like(g_mu, INF))
            sigmas = tuple(float(s) for s in cfg.panel_sigmas)
            while len(sigmas) > 1 and 2 * len(sigmas) * mc > int(cfg.max_panels_local):
                sigmas = sigmas[::2]
            vol_support = []
            for sigma_k in sigmas:
                lo_k = torch.clamp(g_mu - float(sigma_k) * g_beta, min=lo_e, max=hi_e)
                hi_k = torch.clamp(g_mu + float(sigma_k) * g_beta, min=lo_e, max=hi_e)
                vol_support.append(torch.where(valid_m & (g_amp > 0), lo_k, torch.full_like(lo_k, INF)))
                vol_support.append(torch.where(valid_m & (g_amp > 0), hi_k, torch.full_like(hi_k, INF)))

            vol_bp = torch.cat(vol_support, dim=1) if vol_support else None
            if vol_bp is not None and vol_bp.shape[1] > int(cfg.max_panels_local):
                # last resort: quantise (keeps the quadrature budget bounded; the
                # grid is detached so autograd never sees 0 * inf through round())
                width = torch.clamp(hi_e - lo_e, min=1e-9).detach()
                grid = width / float(max(int(cfg.max_panels_local), 1))
                quant = torch.round((vol_bp - lo_e) / grid) * grid + lo_e
                vol_bp = torch.where(torch.isfinite(vol_bp), quant, vol_bp)
            bp = torch.cat([lo_e, hi_e] + ([vol_bp] if vol_bp is not None else []) + [g_st], dim=1)
            panels = build_panels(bp, cfg)
            nodes = panel_nodes(panels, cfg)
            t_nodes, w_nodes = nodes["t"], nodes["w"]

            mu4 = g_mu[:, None, None, :]
            beta4 = g_beta[:, None, None, :]
            amp4 = g_amp[:, None, None, :]
            t4 = t_nodes[:, :, :, None]
            sigma = amp4 * torch.exp(-0.5 * ((t4 - mu4) / beta4) ** 2)
            d_node = cumulative_optical_depth(t4, mu4, beta4, amp4)
            d_lo = cumulative_optical_depth(lo_e[:, None, None, :], mu4, beta4, amp4).reshape(r, 1, 1)
            doc = d_node - d_lo
            emit = torch.sum(sigma[..., None] * g_emit[:, None, None, :, :], dim=3)

            before = g_st[:, None, :] <= panels["lo"][:, :, None] + 1e-12
            factors = torch.where(
                before, 1.0 - g_salpha[:, None, :], torch.ones_like(g_salpha)[:, None, :]
            )
            factor = torch.prod(factors, dim=2)
            t_node = t_run[:, None, None] * torch.exp(-torch.clamp(doc, min=0.0)) * factor[:, :, None]
            wt = w_nodes * t_node
            wT = wt[:, :, :, None]

            color_add = torch.sum(wT * emit, dim=(1, 2))
            w_member = torch.sum(wT * sigma, dim=(1, 2))
            dens = torch.sum(sigma, dim=3)
            depth_add = torch.sum(wt * dens * t_nodes, dim=(1, 2))

            # surface delta events inside the segment
            in_seg = g_st < torch.full_like(g_st, INF)
            g_st_safe = torch.where(in_seg, g_st, torch.zeros_like(g_st))
            d_at = cumulative_optical_depth(
                g_st_safe[:, :, None], g_mu[:, None, :], g_beta[:, None, :], g_amp[:, None, :]
            ) - d_lo.reshape(r, 1)
            before_s = g_st_safe[:, None, :] < g_st_safe[:, :, None] - 1e-12
            pre_s = torch.prod(
                torch.where(before_s, 1.0 - g_salpha[:, None, :], torch.ones_like(g_salpha)[:, None, :]),
                dim=2,
            )
            t_at_s = t_run[:, None] * torch.exp(-torch.clamp(d_at, min=0.0)) * pre_s
            sw = torch.where(in_seg, g_salpha * t_at_s, torch.zeros_like(t_at_s))
            color_add = color_add + torch.sum(sw[:, :, None] * g_scolor, dim=1)
            depth_add = depth_add + torch.sum(
                sw * torch.where(in_seg, g_st, torch.zeros_like(g_st)), dim=1
            )
            normal_add = torch.sum(sw[:, :, None] * g_snormal, dim=1)

            # transmittance after the segment + analytic tail corrections
            d_seg = interval_optical_depth(lo_e, hi_e, g_mu, g_beta, g_amp).reshape(r, 1)
            surf_prod = torch.prod(
                torch.where(in_seg, 1.0 - g_salpha, torch.ones_like(g_salpha)), dim=1
            )
            t_after = t_run * torch.exp(-torch.clamp(d_seg.reshape(r), min=0.0)) * surf_prod
            tail_lo = tail_below(lo_e, g_mu, g_beta, g_amp)
            tail_hi = tail_above(hi_e, g_mu, g_beta, g_amp)
            w_member = w_member + t_run[:, None] * tail_lo + t_after[:, None] * tail_hi
            depth_add = depth_add + torch.sum(
                t_run[:, None] * tail_moment_below(lo_e, g_mu, g_beta, g_amp)
                + t_after[:, None] * tail_moment_above(hi_e, g_mu, g_beta, g_amp),
                dim=1,
            )
            color_add = color_add + torch.sum(
                ((t_run[:, None] * tail_lo)[:, :, None] + (t_after[:, None] * tail_hi)[:, :, None]) * g_emit,
                dim=1,
            )
            weight_add = torch.sum(w_member, dim=1) + torch.sum(sw, dim=1)
            sample_add = (torch.sum(panels["valid"], dim=1) * cfg.gl_nodes * mc).to(torch.long)

            w_all = w_member + sw
            w_sel = torch.where(expensive[:, None], w_all, torch.zeros_like(w_all))

            color_acc = torch.where(expensive[:, None], color_acc + color_add, color_acc)
            weight_sum = torch.where(expensive, weight_sum + weight_add, weight_sum)
            depth_num = torch.where(expensive, depth_num + depth_add, depth_num)
            normal_sum = torch.where(expensive[:, None], normal_sum + normal_add, normal_sum)
            weights_item = weights_item.scatter_add_(1, g_slot, w_sel)
            t_run = torch.where(expensive, t_after, t_run)
            n_samples = n_samples + torch.where(expensive, sample_add, torch.zeros_like(sample_add))

            if debug:
                print(
                    "DBG c=", c, "pos", pos.tolist(), "g_slot", g_slot.tolist(),
                    "w_member", w_member.tolist(), "sw", sw.tolist(),
                )

    depth = torch.where(
        weight_sum > 1e-12, depth_num / torch.clamp(weight_sum, min=1e-12), torch.zeros_like(weight_sum)
    )
    normal_mass = torch.sum(weights_item[:, k:], dim=1)
    normal = torch.where(normal_mass[:, None] > 1e-12, normal_sum, torch.zeros_like(normal_sum))
    return {
        "color": color_acc,
        "depth": depth,
        "transmittance": t_run,
        "weights_vol": weights_item[:, :k],
        "surface_weights": weights_item[:, k:],
        "normal": normal,
        "normal_mass": normal_mass,
        "weight_sum": weight_sum,
        "risk": risk_ray,
        "n_samples": n_samples,
        "n_components": n_components,
        "n_expensive_components": n_exp_comp,
        "expensive": n_exp_comp > 0,
    }


@dataclass
class AdaptiveRenderer:
    """Overlap-aware adaptive renderer (wraps :func:`adaptive_core`)."""

    config: RenderConfig

    def render_batch(self, scene: Scene, batch: RayBatch, chunk: int | None = None) -> Any:
        from .render_core import render_rays

        return render_rays(scene, batch, "adaptive", self.config, chunk=chunk)

    def render_scene(self, scene: Scene) -> Any:
        from .render_core import render_rays

        return render_rays(scene, batch=RayBatch.from_rays(scene.rays, self.config), mode="adaptive", cfg=self.config)

    def render_ray(self, scene: Scene, ray: Ray) -> Any:
        from .oracle_renderer import render_output_to_result

        out = self.render_batch(scene, RayBatch.from_rays([ray], self.config))
        return render_output_to_result(scene, out, 0, "adaptive")

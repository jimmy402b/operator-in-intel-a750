import sys, time
import numpy as np
import torch
from eggs_proto.continuous_renderer import ContinuousRenderConfig, continuous_scene_to_tensors, render_rays_continuous
from eggs_proto.continuous_types import ContinuousScene, make_continuous
from eggs_proto.render_core import RayBatch, RenderConfig
from eggs_proto.types import Ray

device, dtype, chunk, n_prims, n_rays = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(0)
prims = [make_continuous(center=rng.uniform([-0.35,-0.35,-0.02],[0.35,0.35,0.02]),
        normal=np.array([0.0,0.0,1.0]), scale_u=0.03, scale_v=0.03, thickness=5e-3,
        omega=rng.uniform(0.5,2.0), color=rng.uniform(0.1,1.0,size=3), primitive_id=i) for i in range(n_prims)]
rays = [Ray(origin=np.array([rng.uniform(-0.4,0.4), rng.uniform(-0.3,0.3), 1.0]), direction=np.array([0.0,0.0,-1.0]),
        near=0.5, far=2.0, pixel_id=(i//108, i%108)) for i in range(n_rays)]
sc = ContinuousScene(primitives=prims, rays=rays, name="probe")
cfg = ContinuousRenderConfig(mode="fast", dtype=dtype, device=device, gl_nodes=6, max_active=8,
                             ray_chunk=chunk, k_sigma_panel=6.0, k_sigma_support=6.0)
st = continuous_scene_to_tensors(sc, cfg)
batch = RayBatch.from_rays(sc.rays, RenderConfig(dtype=dtype, device=device, ray_chunk=chunk))
names = ("center","tangent_u","tangent_v","normal","scale_u","scale_v","thickness","integrated_density","color")
for n in names: getattr(st, n).requires_grad_(True)
state = {}

def once():
    out = render_rays_continuous(batch, st, cfg, chunk=chunk)
    loss = out.color.mean() + out.depth_emission.mean() + out.normal.sum()*0.0
    state["loss"] = float(loss.detach()); state["color"] = float(out.color.abs().max())
    loss.backward()
    for n in names: getattr(st, n).grad = None

for _ in range(2): once()
if device == "xpu": torch.xpu.synchronize()
t0 = time.perf_counter(); once()
if device == "xpu": torch.xpu.synchronize()
dt = time.perf_counter() - t0
peak = torch.xpu.max_memory_allocated()/2**20 if device == "xpu" else 0.0
print(f"{device} {dtype} chunk={chunk} prims={n_prims} rays={n_rays} fwd+bwd {dt:.3f}s peak_MB={peak:.0f} loss={state['loss']:.6f}", flush=True)

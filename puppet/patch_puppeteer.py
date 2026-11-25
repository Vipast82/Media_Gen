"""Patches to the pinned Puppeteer checkout, applied at image build (each one must match or the build fails).

Speed and memory on a 16 GB card (round-2 chat test: fitting a 5 s clip took 1.5-2.5 h at 200 iterations):
1. CoTracker3 tracks the points in chunks (PUPPET_TRACK_CHUNK, default 1000): its one-pass correlation volume for
   thousands of points needed ~9 GB more than the card had. Same tracks per point, lower peak memory.
2. Track at most PUPPET_MAX_TRACK_POINTS visible vertices (default 4000). Puppeteer tracked every visible vertex (up
   to 15000) but the fit only ever uses a random 4000 of them, so the rest was wasted tracking time.
3. Anomaly detection off: optimization.py switched on torch.autograd.set_detect_anomaly(True), a debugging mode that
   slows every backward pass a lot.
4. Coarse-to-fine rasterisation: the renderer used bin_size=0 (the naive rasteriser tests every pixel against every
   face). Bins of PUPPET_BIN_SIZE px (default 64) with room for PUPPET_MAX_FACES_PER_BIN faces (puppet_job.py sets
   it from the mesh; no face is dropped) give the same picture.
5. Rasterise each iteration once: colour, silhouette, depth and flow each rasterised the same 50 meshes again; now
   they share one set of fragments (same rasteriser settings, so the same result).
6. Read the optical flow files once instead of from disk on every iteration, and free the depth model after use.
7. Every iteration is logged with its time ("Iter N/M"), so puppet_job.py can show progress and measure the speed.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/puppeteer")


def patch(rel: str, old: str, new: str, what: str, count: int = 1) -> None:
    p = root / rel
    s = p.read_text()
    if s.count(old) != count:
        sys.exit(f"patch_puppeteer: {what}: {rel} has changed ({s.count(old)} matches); update the patch")
    p.write_text(s.replace(old, new))
    print("patch_puppeteer:", what)


# 1 -------------------------------------------------------------------------------------------- CoTracker chunks
patch("animation/third_partys/co_tracker/save_track.py", """    pred_tracks, pred_visibility = model(
        video,
        queries = queries,
        # grid_size=10,
        grid_query_frame=0,
        backward_tracking=False,
        # segm_mask=segm_mask
    )""", """    # media-gen patch: track the points in chunks (the one-pass correlation volume ran a 16 GB card out of memory)
    chunk = max(1, int(os.environ.get("PUPPET_TRACK_CHUNK", "1000")))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    parts_t, parts_v = [], []
    with torch.no_grad():
        for c0 in range(0, queries.shape[1], chunk):
            t_, v_ = model(
                video,
                queries = queries[:, c0:c0 + chunk],
                grid_query_frame=0,
                backward_tracking=False,
            )
            parts_t.append(t_)
            parts_v.append(v_)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    pred_tracks, pred_visibility = torch.cat(parts_t, dim=2), torch.cat(parts_v, dim=2)""", "CoTracker tracks in chunks")

# 2 ------------------------------------------------------------------------------------------ fewer tracked points
patch("animation/utils/save_utils.py", "    MAX_VISIBLE_POINTS = 15000\n",
      "    MAX_VISIBLE_POINTS = int(os.environ.get(\"PUPPET_MAX_TRACK_POINTS\", \"4000\"))  # media-gen patch (was 15000)\n",
      "track only the points the fit uses")

# 3 ----------------------------------------------------------------------------------------- no anomaly detection
patch("animation/optimization.py", "        torch.autograd.set_detect_anomaly(True)\n",
      "        torch.autograd.set_detect_anomaly(False)  # media-gen patch: a debugging mode, very slow\n",
      "anomaly detection off")

# 4 ------------------------------------------------------------------------------------- coarse-to-fine rasteriser
patch("animation/renderer.py", """                "faces_per_pixel": 1,
                "bin_size": 0,
                "cull_backfaces": False
            }""", """                "faces_per_pixel": 1,
                # media-gen patch: binned (coarse-to-fine) rasterisation; bin_size 0 tested every face at every pixel
                "bin_size": int(os.environ.get("PUPPET_BIN_SIZE", "64")),
                "max_faces_per_bin": int(os.environ.get("PUPPET_MAX_FACES_PER_BIN", "100000")),
                "cull_backfaces": False
            }""", "binned rasterisation")
patch("animation/renderer.py", "import numpy as np\nimport torch\nimport cv2\n",
      "import os\nimport numpy as np\nimport torch\nimport cv2\n", "renderer imports os")

# 5 ------------------------------------------------------------------------------- one rasterisation per iteration
patch("animation/optimization.py", """        batch_size = images_batch.shape[0]
        meshes = [model.get_mesh(t) for t in range(batch_size)]
        pred_images_all = renderer.render_batch(meshes)
""", """        batch_size = images_batch.shape[0]
        meshes = [model.get_mesh(t) for t in range(batch_size)]
        # media-gen patch: rasterise the batch once; colour, silhouette, depth and flow share the fragments
        _batch = join_meshes_as_batch([renderer._prepare_scene_mesh(m) for m in meshes])
        fragments = renderer.renderer.rasterizer(_batch)
        pred_images_all = renderer.renderer.shader(fragments, _batch)
""", "one rasterisation: colour")
patch("animation/optimization.py", """        silhouette_soft = renderer.render_silhouette_batch(meshes).squeeze()
""", """        silhouette_soft = renderer.silhouette_renderer.shader(fragments, _batch)[..., 3:].squeeze()
""", "one rasterisation: silhouette")
patch("animation/optimization.py", """        fragments = renderer.get_rasterization_fragments(meshes)
        zbuf_depths = fragments.zbuf[..., 0]""", """        zbuf_depths = fragments.zbuf[..., 0]""", "one rasterisation: depth")
patch("animation/optimization.py", """        flow_loss = calculate_flow_loss(flow_dirs, self.device, mask, renderer, model)
""", """        _lu._FRAGMENTS = fragments
        try:
            flow_loss = calculate_flow_loss(flow_dirs, self.device, mask, renderer, model)
        finally:
            _lu._FRAGMENTS = None
""", "one rasterisation: flow")
patch("animation/optimization.py", "from third_partys.co_tracker.save_track import save_track\n",
      "from third_partys.co_tracker.save_track import save_track\nimport time as _time\nimport utils.loss_utils as _lu\n"
      "from pytorch3d.structures import join_meshes_as_batch\n", "optimization imports")
patch("animation/utils/loss_utils.py", """    batch_meshes = join_meshes_as_batch([join_meshes_as_scene(m) for m in meshes]).to(device)
    fragments    = renderer.renderer.rasterizer(batch_meshes)
""", """    batch_meshes = join_meshes_as_batch([join_meshes_as_scene(m) for m in meshes]).to(device)
    # media-gen patch: reuse the iteration's fragments (same meshes, same rasteriser)
    fragments    = _FRAGMENTS if _FRAGMENTS is not None else renderer.renderer.rasterizer(batch_meshes)
""", "flow reuses the fragments")

# 6 ------------------------------------------------------------------------------- flow files once, depth model freed
patch("animation/utils/loss_utils.py", """    flows_np = load_optical_flows(flow_dir, T)
    flow_gt = torch.from_numpy(flows_np).float().to(device)  # [T-1, H, W, 2]
""", """    # media-gen patch: read the flow files once, not on every iteration
    key = (str(flow_dir), T, str(device))
    flow_gt = _FLOW_CACHE.get(key)
    if flow_gt is None:
        flows_np = load_optical_flows(flow_dir, T)
        flow_gt = _FLOW_CACHE[key] = torch.from_numpy(flows_np).float().to(device)  # [T-1, H, W, 2]
""", "flow files read once")
patch("animation/utils/loss_utils.py", "from pathlib import Path\n",
      "from pathlib import Path\n_FRAGMENTS = None    # media-gen patch\n_FLOW_CACHE = {}    # media-gen patch\n",
      "loss_utils globals")
patch("animation/optimization.py", """        depth_gt_raw = prepare_depth(
            flow_dirs.replace('flow', 'depth'), real_rgb, self.device, depth_module
        )
""", """        depth_gt_raw = prepare_depth(
            flow_dirs.replace('flow', 'depth'), real_rgb, self.device, depth_module
        )
        del depth_module                      # media-gen patch: the depth model isn't used again
        torch.cuda.empty_cache()
        _t0 = _time.time()
""", "depth model freed")

# 7 ------------------------------------------------------------------------------------------- per-iteration timing
patch("animation/optimization.py", """            if iteration % 5 == 0:
                self.logger.info(f"Iter {iteration}: {loss_desc}")
""", """            if iteration % 5 == 0:
                self.logger.info(f"Iter {iteration}: {loss_desc}")
            # media-gen patch: progress and speed for the puppet service
            print(f"MG_ITER {iteration + 1}/{n_iters} {_time.time() - _t0:.1f}", flush=True)
""", "iteration timing")

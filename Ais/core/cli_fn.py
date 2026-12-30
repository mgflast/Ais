import os, sys, time, math, shutil, shlex, multiprocessing, glob, itertools, glfw, json, random, fnmatch
import zarrfile as mrcfile   # mrcfile's API; also reads and writes .zarr stores
import Ais.core.micrographs as micrographs
micrographs.enable()   # again here: spawned segment/extract workers import this module, not Ais.main
from collections import Counter
from Ais.core.volumes import (ZARR_EXT, segmentation_format, DEFAULT_SEGMENTATION_FORMAT, volume_ext, is_volume,
                              glob_volumes, one_per_stem, find_volume, remove_volume, encode_segmentation)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # suppress TF C++ INFO and WARNING before import
from Ais.core.platform import multi_gpu_supported, xla_supported
from Ais.core.se_frame import SEFrame
from Ais.core.se_model import SEModel
from Ais.core.segmentation_editor import QueuedExport
from Ais.core.normalization import global_stats, NORM_GLOBAL_MAD
from Ais.core.zscale import z_factor, scale_volume_z, unscale_z
import Ais.core.config as cfg
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
import numpy as np


class _XLAModel:
    """The cloned inference model behind one XLA-compiled function (``ais segment --xla``).

    Called like the model, so the slice loop and _infer_slab are unchanged. XLA compiles once per
    input shape and fuses the work between the convolutions. If a call raises (e.g. an older
    TensorFlow/cuDNN whose fused convolutions fail under XLA), that call and all later ones run on
    the plain model instead, after one warning, so a run never fails because of --xla.
    """

    def __init__(self, model):
        self.model = model
        self._compiled = tf.function(lambda x: model(x, training=False), jit_compile=True)
        self._fallback = False

    def __call__(self, x, training=False):
        if not self._fallback:
            try:
                return self._compiled(tf.convert_to_tensor(x))
            except Exception as e:
                self._fallback = True
                reason = (str(e).strip().splitlines() or [''])[0][:200]
                print(f"warning: XLA failed ({type(e).__name__}: {reason}); continuing without XLA.")
        return self.model(x, training=False)


class _GraphModel:
    """The cloned inference model behind one tf.function without XLA: how ``ais segment`` runs on Keras 3 without
    --xla. Keras 3 dispatches every layer of an eagerly called model through its own op layer, which makes each call
    more than twice as slow as in Keras 2; traced into one TensorFlow graph, a call is faster than either.
    """

    def __init__(self, model):
        self.model = model
        self._call = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def __call__(self, x, training=False):
        return self._call(tf.convert_to_tensor(x))


def glfw_init():
    if not glfw.init():
        raise Exception("Could not initialize GLFW library for headless start!")
    glfw.window_hint(glfw.VISIBLE, False)
    window = glfw.create_window(1, 1, "invisible window", None, None)
    if not window:
        glfw.terminate()
        raise Exception("Could not create invisible window!")
    glfw.make_context_current(window)
    return window


def _pad_volume(volume):
    _, k, l = volume.shape
    pad_k = ((32 - (k % 32)) % 32) + 64
    pad_l = ((32 - (l % 32)) % 32) + 64

    padding_dim_k = (pad_k // 2, pad_k - pad_k // 2)
    padding_dim_l = (pad_l // 2, pad_l - pad_l // 2)
    volume = np.pad(volume, ((0, 0), padding_dim_k, padding_dim_l), mode='reflect')
    return volume, (*padding_dim_k, *padding_dim_l)


def _remove_padding(volume, padding):
    pt, pb, pl, pr = padding
    return volume[:, pt:None if pb == 0 else -pb, pl:None if pr == 0 else -pr]


def scale_volume_xy(volume, scale_factor):
    from skimage.transform import resize
    if np.abs(1.0 - scale_factor) < 0.05:
        return volume
    else:
        new_shape = np.round([volume.shape[0], volume.shape[1] * scale_factor, volume.shape[2] * scale_factor]).astype(int)
        return resize(volume, new_shape, anti_aliasing=True)


def _parse_input_for_slice(input_volume, j, model_depth, model_dimensionality):
    n_slices, _, _ = input_volume.shape
    if model_dimensionality == 2 or model_depth <= 1:
        return input_volume[np.clip(j, 0, n_slices - 1)][..., np.newaxis]
    half = model_depth // 2
    idx = np.clip(np.arange(j - half, j - half + model_depth), 0, n_slices - 1)
    slab = input_volume[idx, :, :]
    if model_dimensionality == 3:
        return np.transpose(slab, (1, 2, 0))[..., np.newaxis]
    else:
        return np.transpose(slab, (1, 2, 0))


INFERENCE_TILE_3D = 512         # CLI 3D XY tile size (net is fully-conv, so decoupled from box_size)
INFERENCE_OVERLAP_PX_3D = 64    # discarded border per tile side, as in easymode; stride = tile - 2*overlap


def _tile_starts(n, tile, stride):
    """Start offsets covering [0, n) with `tile`-wide windows, last one flush against the end."""
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


def _infer_slab(model, vi, depth, z_start, z_end, jitter_half=0, tile=None, overlap=None, z_stride=None):
    """Slab (3D) inference for a model that emits a full Z-slab: cover [z_start, z_end) with
    depth-`depth` slabs AND tile each slab in XY, run each tile, and stitch.

    In Z, each slab contributes only its central slices, away from its top and bottom (zero-padded,
    one-sided context), and neighbouring slabs are blended over the few slices they share. The layout
    comes from SEModel.slab_plan: slabs step by z_stride (default: the model's depth // 2), or less
    if the output positions that training supervised leave no room to overlap otherwise. Slabs that
    reach past the top or bottom of the volume are filled by reflection.

    In XY only each tile's centre contributes, its `overlap` border being covered by the
    neighbouring tile's centre (same scheme as the GUI's boxes_to_slice). One tile per model call.
    tile < 0 disables XY tiling: the whole plane goes through in one piece, as it used to.
    vi is (Z, Y, X); slices outside [z_start, z_end) are left at 0."""
    nz, ny, nx = vi.shape
    lead, step, w = SEModel.slab_plan(depth, z_stride, jitter_half)   # lead: slab index of the first slice it contributes
    z_start, z_end = max(0, z_start), min(z_end, nz)
    # slab z0; may lie outside the volume. The first slices are blended too, hence the earlier start
    starts = list(range(z_start - lead - (len(w) - step), z_end - lead, step))

    # ---- XY tiling: reflect-pad so boundary tiles see real context, then cover the padded plane
    # with tile-sized windows. vi arrives already padded by _pad_volume; `context` adds the border
    # the centre-only mask trims, so the real image is covered by tile CENTRES, not trimmed edges.
    if tile is not None and int(tile) < 0:   # -1: no tiling, whole (already 32-aligned) plane at once
        ty, tx, margin, context = ny, nx, 0, 0
    else:
        ty = tx = max(32, int(tile or INFERENCE_TILE_3D) // 32 * 32)   # the encoder pools XY 4x; off-multiples desync the skips
        margin = int(INFERENCE_OVERLAP_PX_3D if overlap is None else overlap)
        if margin > ty // 3:   # as in easymode: keep the stride at a workable >= tile/3
            print("\033[93m" + f'warning: an overlap of {margin} is too large for a tile size of {ty}; '
                  f'reducing it to {ty // 3}.' + "\033[0m")
            margin = ty // 3
        context = max(64, margin)

    def _pad_for_tiles(n, t):
        stride_xy = t - 2 * margin
        padded = max(t, n + 2 * context)
        padded += (stride_xy - (padded - t) % stride_xy) % stride_xy   # align so tiles cover exactly
        return context, padded - n - context

    (ply, phy), (plx, phx) = _pad_for_tiles(ny, ty), _pad_for_tiles(nx, tx)
    py, px = ny + ply + phy, nx + plx + phx

    # XY-pad one slab at a time, not the whole volume (that would cost ~1 GB for a big tomogram).
    # jobs are z0-major and batches are contiguous, so each slab is built exactly once.
    _cache = {'z0': None, 'slab': None}

    def _padded_slab(z0):
        if _cache['z0'] != z0:
            s = vi[SEModel.reflect_z(np.arange(z0, z0 + depth), nz)]   # reflects past the volume's ends
            _cache['z0'], _cache['slab'] = z0, np.pad(s, ((0, 0), (ply, phy), (plx, phx)), mode='reflect')
        return _cache['slab']

    mask = np.ones((ty, tx), dtype=np.float32)
    if margin > 0:
        mask[:margin, :] = 0
        mask[-margin:, :] = 0
        mask[:, :margin] = 0
        mask[:, -margin:] = 0

    jobs = [(z0, y0, x0) for z0 in starts
            for y0 in _tile_starts(py, ty, ty - 2 * margin)
            for x0 in _tile_starts(px, tx, tx - 2 * margin)]

    # every XY tile runs for every Z slab, so coverage separates: cnt[z,y,x] = cnt_z[z] * cnt_xy[y,x]
    acc = np.zeros_like(vi, dtype=np.float32)
    cnt_z = np.zeros(nz, dtype=np.float32)
    cnt_xy = np.zeros((ny, nx), dtype=np.float32)
    seen_z, seen_xy = set(), set()

    for z0, y0, x0 in jobs:
        slab = _padded_slab(z0)[:, y0:y0 + ty, x0:x0 + tx]
        inp = np.transpose(slab, (1, 2, 0))[np.newaxis, ..., np.newaxis]   # (1, tile, tile, depth, 1)
        out = np.squeeze(model(inp, training=False).numpy(), axis=(0, -1))   # (tile, tile, depth)

        # volume slices this slab contributes, clipped to the requested range, and their weights
        a0, a1 = max(z0 + lead, z_start), min(z0 + lead + len(w), z_end)
        wz = w[a0 - z0 - lead:a1 - z0 - lead]
        # tile spans padded rows [y0, y0+tile) -> unpadded [y0-ply, ...); clip to the real plane
        oy, ox = y0 - ply, x0 - plx
        sy0, sy1 = max(0, oy), min(ny, oy + ty)
        sx0, sx1 = max(0, ox), min(nx, ox + tx)
        if sy0 >= sy1 or sx0 >= sx1:
            continue
        ty0, tx0 = sy0 - oy, sx0 - ox
        m = mask[ty0:ty0 + (sy1 - sy0), tx0:tx0 + (sx1 - sx0)]
        o = np.transpose(out, (2, 0, 1))[a0 - z0:a1 - z0, ty0:ty0 + (sy1 - sy0), tx0:tx0 + (sx1 - sx0)]
        acc[a0:a1, sy0:sy1, sx0:sx1] += wz[:, None, None] * m[None, :, :] * o
        # each distinct tile / slab start contributes to its count exactly once, even though the
        # same z0 recurs across tiles and the same tile across slabs
        if z0 not in seen_z:
            cnt_z[a0:a1] += wz
            seen_z.add(z0)
        if (y0, x0) not in seen_xy:
            cnt_xy[sy0:sy1, sx0:sx1] += m
            seen_xy.add((y0, x0))

    si = np.zeros_like(vi, dtype=np.float32)
    for z in range(z_start, z_end):   # per-slice, so the (nz, ny, nx) denominator is never materialised
        dz = cnt_z[z] * cnt_xy
        np.divide(acc[z], dz, out=si[z], where=dz > 0)
    return si


def _preprocess_tomo(tomo_path, model_apix, normalization=None, data_apix=None):
    with mrcfile.open(tomo_path) as m:
        if normalization == NORM_GLOBAL_MAD and m.data.dtype == np.int8:
            volume = m.data.view(np.uint8).astype(np.float32)   # match GUI/extract int8 convention
        else:
            volume = m.data.astype(np.float32)
        volume_apix = float(m.voxel_size.x)
        in_voxel_size = m.voxel_size
        original_shape = volume.shape
    if data_apix is not None:
        # user override of the header value; 0.0 means segment at the native scale (no rescaling)
        volume_apix = float(data_apix) if data_apix > 0.0 else float(model_apix or volume_apix)
    elif model_apix is not None and volume_apix == 1.0:
        print(f'warning: {tomo_path} header lists voxel size as 1.0 A/px, which might be incorrect.')
    if volume_apix == 0.0:
        print(f'warning: volume apix is 0.0 so we cannot determine the scaling factor. we will assume the real pixel size is 10.0')
        volume_apix = 10.0
    global_norm = normalization == NORM_GLOBAL_MAD
    if global_norm:   # whole-volume stat at native resolution, before rescale
        center, scale = global_stats(volume)
        volume -= center
        volume /= scale
    if model_apix is not None:
        volume = scale_volume_xy(volume, volume_apix / float(model_apix))
    # Z to the 10 A slice spacing the models were trained at (-data-apix 0 disallows any rescaling)
    if data_apix != 0.0:
        volume = scale_volume_z(volume, z_factor(volume_apix))
    if not global_norm:   # legacy: per-slice
        for k in range(volume.shape[0]):
            sl = volume[k]
            sl -= sl.mean()
            sl /= sl.std() + 1e-6
            volume[k] = sl
    volume, padding = _pad_volume(volume)
    return {
        'volume': volume,
        'original_shape': original_shape,
        'padding': padding,
        'volume_apix': volume_apix,
        'in_voxel_size': in_voxel_size,
        'needs_resize': model_apix is not None or volume.shape[0] != original_shape[0],
    }


def _bin_volume_xy(vol, b=1):
    if b == 1:
        return vol
    else:
        j, k, l = vol.shape
        vol = vol[:, :k // b * b, :l // b * b]
        vol = vol.reshape((j, k // b, b, l // b, b)).mean(4).mean(2)
        return vol


_PLACEHOLDER_BYTES = 8192   # the 10x10x10 claim file is ~5 kB; a real segmentation is megabytes
_PLACEHOLDER_SHAPE = (10, 10, 10)
_claimed_outputs = set()    # claim files THIS process wrote and has not yet overwritten with real data


def _claim_output(path, overwrite=False):
    """Write the placeholder that marks a tomogram as taken. Without overwrite it is created
    exclusively (mkdir for a directory .zarr store, O_EXCL for a file: .mrc or a zip .zarr), so of
    two jobs that reach the same tomogram at once only one gets it."""
    if not overwrite:
        try:
            if path.endswith(ZARR_EXT) and mrcfile.default_store() == 'dir':
                os.mkdir(path)
            else:
                open(path, 'xb').close()
        except FileExistsError:
            return False
    _claimed_outputs.add(path)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.zeros(_PLACEHOLDER_SHAPE, dtype=np.float32))
        mrc.voxel_size = 1.0
    return True


def _is_placeholder(path):
    """A claim file, not a segmentation. A .mrc by its size; a .zarr store (zip or directory) by its
    shape, as an empty but real segmentation can be tiny (a store whose header cannot be read yet
    is an unfinished claim)."""
    if path.endswith(ZARR_EXT) or os.path.isdir(path):
        try:
            with mrcfile.open(path, header_only=True) as m:
                return (int(m.header.nz), int(m.header.ny), int(m.header.nx)) == _PLACEHOLDER_SHAPE
        except Exception:
            return True
    return os.path.getsize(path) <= _PLACEHOLDER_BYTES


def _release_output(path, remove=False):
    """remove=True on failure: delete the placeholder (or partial output) so a rerun retries it."""
    _claimed_outputs.discard(path)
    if remove:
        try:
            remove_volume(path)
        except OSError:
            pass


def _drop_claimed_outputs():
    """Remove the claim files this process is still holding, on cancellation. Only its own: sibling
    jobs on other nodes segment into the same directory, and their claim files mark tomograms they
    are still working on. The placeholder check keeps a just-finished real segmentation safe."""
    for path in list(_claimed_outputs):
        _claimed_outputs.discard(path)
        try:
            if _is_placeholder(path):
                remove_volume(path)
        except OSError:
            pass


def _exit_on_sigterm(signum, frame):
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # Slurm and the parent both send one; the second must not cut the cleanup short
    sys.exit(1)


def _join_workers(processes, grace=60):
    """Wait for the worker processes. On SIGTERM (scancel) pass it on and give the workers time to
    drop their claims before exiting: Slurm kills the rest of the job step once this process is gone."""
    import signal

    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for p in processes:
            if p.is_alive():
                p.terminate()
        deadline = time.time() + grace
        for p in processes:
            p.join(timeout=max(0.0, deadline - time.time()))
        for p in processes:
            if p.is_alive():
                p.kill()
        sys.stdout.flush()
        os._exit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for p in processes:
            while p.is_alive():   # a timeout, so the handler also gets to run on Windows
                p.join(timeout=1)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _segmentation_thread(*args, **kwargs):
    """Run in a multiprocessing child, which exits without atexit handlers: the cleanup is a
    finally, and SIGTERM (scancel, terminate()) is turned into SystemExit so that it runs."""
    import signal
    try:
        signal.signal(signal.SIGTERM, _exit_on_sigterm)
    except (ValueError, OSError):
        pass
    try:
        sys.stdout.reconfigure(line_buffering=True)   # progress shows up live under sbatch
    except (AttributeError, ValueError):
        pass
    try:
        _segment_tomograms(*args, **kwargs)
    finally:
        _drop_claimed_outputs()


def _segment_tomograms(model_path, data_paths, output_dir, gpu_id, test_time_augmentation=1, overwrite=False, model_apix=None, postprocessing_sigma=(0, 0, 0), batch_size=16, n_workers=4, center=100.0, tile_size=None, overlap=None, data_apix=None, z_stride=None, xla=False, output_format=DEFAULT_SEGMENTATION_FORMAT):
    from Ais.core.keras_compat import KERAS_3, with_free_input

    xla = xla_supported(xla)

    if isinstance(gpu_id, int):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    se_model = SEModel(no_glfw=True)
    se_model.load(model_path, compile=False)
    model_depth = se_model.model_depth
    model_dimensionality = 2.5 if model_depth > 1 else 2    # or it can be 3, see elif rank == 5 below
    model = se_model.model
    if model_apix is None:
        model_apix = se_model.apix
    input_shape = model.input_shape
    rank = len(input_shape)

    if rank == 5:
        model_dimensionality = 3
    elif rank != 4:
        raise ValueError(f"Unsupported model input rank: {input_shape}")

    new_model = with_free_input(model)
    # a slab model emits a full Z-slab (rank-5 output); it needs Z-tiled slab inference rather
    # than the per-slice window loop.
    is_slab = (len(new_model.output_shape) == 5)
    if xla:
        new_model = _XLAModel(new_model)
    elif KERAS_3:
        new_model = _GraphModel(new_model)

    import threading
    import queue as _queue
    from concurrent.futures import ThreadPoolExecutor

    N = len(data_paths)
    start_time = time.time()
    completed = [0]
    processed = [0]
    last_completion_time = [start_time]

    def _eta_str():
        done = completed[0]
        remaining = N - done
        if processed[0] == 0:
            eta = "--:--:--"
        else:
            avg = (time.time() - start_time) / processed[0]
            remaining_secs = int(avg * remaining)
            eta = f"{remaining_secs // 3600:02d}:{(remaining_secs % 3600) // 60:02d}:{remaining_secs % 60:02d}"
        this_tomo_secs = int(time.time() - last_completion_time[0])
        this_tomo = f"{this_tomo_secs // 60:02d}:{this_tomo_secs % 60:02d}"
        return f"{eta} ({this_tomo} this tomo)"

    def _print(j, p, skipped=False):
        print(f"{j + 1}/{N} (GPU {gpu_id}) - {os.path.basename(model_path)} - {os.path.basename(p)}{' [skipped]' if skipped else ''} - eta {_eta_str()}")
        last_completion_time[0] = time.time()

    def _postprocess(j, p, out_path, seg, prepared):
        from scipy.ndimage import gaussian_filter, zoom
        ok = False
        try:
            if prepared['needs_resize']:
                seg = unscale_z(seg, prepared['original_shape'][0])
                sy = prepared['original_shape'][1] / seg.shape[1]
                sx = prepared['original_shape'][2] / seg.shape[2]
                seg = zoom(seg, (1.0, sy, sx), order=1, prefilter=False)
            if postprocessing_sigma != (0, 0, 0):
                seg = gaussian_filter(seg, np.array(postprocessing_sigma) / prepared['volume_apix'])
            seg = encode_segmentation(seg, output_format)
            with mrcfile.new(out_path, overwrite=True) as mrc:
                mrc.set_data(seg)
                mrc.voxel_size = prepared['in_voxel_size']
            ok = True
        except Exception as e:
            print(f"Error postprocessing {p}:\n{e}")
            return False
        finally:
            _release_output(out_path, remove=not ok)
        completed[0] += 1
        processed[0] += 1
        _print(j, p)
        return True

    # shared pool handles both preproc and postproc — threads flow naturally toward whichever has work
    executor = ThreadPoolExecutor(max_workers=n_workers)

    # submitter thread: enqueues preproc futures; bounded queue limits memory
    preproc_q = _queue.Queue(maxsize=n_workers)

    out_paths = [os.path.join(output_dir, os.path.basename(os.path.splitext(p)[0]) + "__" + se_model.title + volume_ext(output_format)) for p in data_paths]

    def _submit_preproc():
        for j, (p, out_path) in enumerate(zip(data_paths, out_paths)):
            if os.path.exists(out_path) and not overwrite:   # cheap pre-filter; the inference loop
                preproc_q.put(('skip', j, p, out_path, None))   # checks again just before it starts
            else:
                preproc_q.put(('ready', j, p, out_path, executor.submit(_preprocess_tomo, p, model_apix, se_model.normalization, data_apix)))
        preproc_q.put(None)

    threading.Thread(target=_submit_preproc, daemon=True).start()

    # --- inference loop (main thread, GPU) ---
    r = [0, 1, 2, 3, 0, 1, 2, 3]
    f = [0, 0, 0, 0, 1, 1, 1, 1]
    print(f"GPU {gpu_id} - starting inference with {model_dimensionality}D model '{se_model.title}' at {model_apix} A/px (n_workers = {n_workers}, tta = {test_time_augmentation}).")
    postproc_futures = []
    failures = 0
    while True:
        item = preproc_q.get()
        if item is None:
            break
        kind, j, p, out_path, payload = item
        if kind == 'skip':
            completed[0] += 1
            _print(j, p, skipped=True)
            continue
        try:
            prepared = payload.result()  # wait for preproc to finish if not done yet
        except Exception as e:
            print(f"Error preprocessing {p}:\n{e}")
            failures += 1
            continue
        # claim right before starting: a sibling job on another node may have taken this
        # tomogram while it was queued or preprocessing here
        try:
            claimed = _claim_output(out_path, overwrite)
        except Exception as e:
            _release_output(out_path, remove=out_path in _claimed_outputs)   # only if we created it
            print(f"Error writing placeholder for {p}:\n{e}")
            failures += 1
            continue
        if not claimed:
            completed[0] += 1
            _print(j, p, skipped=True)
            continue
        try:
            volume = prepared['volume']
            padding = prepared['padding']
            pt, pb, pl, pr = padding
            seg = np.zeros((volume.shape[0], volume.shape[1] - pt - pb, volume.shape[2] - pl - pr), dtype=np.float32)
            for k in range(test_time_augmentation):
                vi = np.rot90(volume, k=r[k], axes=(1, 2))
                if f[k]: vi = np.flip(vi, axis=2)
                si = np.zeros_like(vi, dtype=np.float32)
                n_z = vi.shape[0]
                frac = np.clip(center / 100.0, 0.0, 1.0)
                n_center = max(1, int(round(n_z * frac)))
                z_start = (n_z - n_center) // 2
                z_end = z_start + n_center
                if is_slab:
                    si = _infer_slab(new_model, vi, model_depth, z_start, z_end, se_model.z_jitter // 2, tile_size, overlap, z_stride)
                else:
                    for bs in range(z_start, z_end, batch_size):
                        bjs = list(range(bs, min(bs + batch_size, z_end)))
                        inp = np.stack([_parse_input_for_slice(vi, bj, model_depth, model_dimensionality) for bj in bjs])
                        if xla and len(bjs) < batch_size:   # keep one batch shape, so XLA doesn't recompile for every tomogram's last batch
                            inp = np.concatenate([inp, np.zeros((batch_size - len(bjs),) + inp.shape[1:], dtype=inp.dtype)])
                        res = new_model(inp, training=False).numpy()
                        for i, bj in enumerate(bjs):
                            si[bj] = np.squeeze(res[i])
                if f[k]: si = np.flip(si, axis=2)
                si = np.rot90(si, k=-r[k], axes=(1, 2))
                seg += _remove_padding(si, padding)
            seg = np.clip(seg / test_time_augmentation, 0.0, 1.0)
            postproc_futures.append(executor.submit(_postprocess, j, p, out_path, seg, prepared))
        except Exception as e:
            _release_output(out_path, remove=True)
            failures += 1
            print(f"Error segmenting {p}:\n{e}")

    for fut in postproc_futures:
        if not fut.result():
            failures += 1
    executor.shutdown(wait=False)
    unfinished = [o for o in out_paths if os.path.exists(o) and _is_placeholder(o)]
    if unfinished:
        print('\033[93m' + f"GPU {gpu_id}: {len(unfinished)} tomogram(s) are claimed but not segmented - another job is still working on them, or a cancelled job left the claim (delete it to redo):\n  " + "\n  ".join(os.path.basename(o) for o in unfinished) + '\033[0m')
    if failures:
        print(f"GPU {gpu_id}: {failures} tomogram(s) failed; their outputs were removed so a rerun will retry them.")
        sys.exit(1)


def dispatch_parallel_segment(model_path, data_patterns, output_directory, gpus, test_time_augmentation=1, parallel=1, overwrite=0, processing_apix=None, postprocessing_sigma=(0, 0, 0), batch_size=16, n_workers=None, center=100.0, tile_size=None, overlap=None, data_apix=None, z_stride=None, xla=False, output_format=DEFAULT_SEGMENTATION_FORMAT):
    output_format = segmentation_format(output_format)   # fail before any GPU process starts or claims an output
    if n_workers is None:
        n_workers = min(16, max(1, (os.cpu_count() or 1) // len(gpus)))
    if not os.path.isabs(model_path):
        model_path = os.path.join(os.getcwd(), model_path)

    # Normalise data_directory to a list of patterns/paths
    if isinstance(data_patterns, (list, tuple)):
        patterns = list(data_patterns)
    else:
        patterns = [data_patterns]

    # Make patterns absolute where appropriate
    abs_patterns = []
    for p in patterns:
        if not os.path.isabs(p):
            p = os.path.join(os.getcwd(), p)
        abs_patterns.append(p)
    patterns = abs_patterns

    # Make output directory absolute
    if not os.path.isabs(output_directory):
        output_directory = os.path.join(os.getcwd(), output_directory)
    os.makedirs(output_directory, exist_ok=True)

    # Collect all .mrc / .zarr inputs from all patterns
    all_data_paths = []
    for p in patterns:
        if p.endswith('.txt') and os.path.isfile(p):
            # .txt file with one tomogram path per line (e.g. a pom subset) (260331)
            with open(p) as f:
                for line in f:
                    entry = line.strip()
                    if entry:
                        if not is_volume(entry):
                            entry += '.mrc'
                        all_data_paths.append(find_volume(entry) or entry)   # the .zarr if only that exists
        elif os.path.isdir(p) and not p.rstrip('/\\').endswith(ZARR_EXT):
            # Treat as directory: pick up all .mrc files and .zarr stores
            all_data_paths.extend(glob_volumes(os.path.join(p, "*.mrc")))
        else:
            # Treat as glob pattern or explicit file (a .zarr store is a directory, but one volume)
            matches = glob.glob(p.rstrip('/\\'))
            all_data_paths.extend(matches)

    # dedupe + sort to a canonical order, then shuffle with a fixed seed: a many-dataset run
    # interleaves datasets (a representative mix sooner) but the order is reproducible - the same
    # set of tomograms always yields the same (pseudo-random) order
    all_data_paths = sorted(f for f in set(all_data_paths) if is_volume(f))
    random.Random(0).shuffle(all_data_paths)

    if len(all_data_paths) == 0:
        print(f"No .mrc or .zarr volumes found for data_directory={patterns}. Nothing to do.")
        return

    # Divide work over GPUs
    data_div = {gpu: [] for gpu in gpus}
    for gpu, data_path in zip(itertools.cycle(gpus), all_data_paths):
        data_div[gpu].append(data_path)

    if parallel == 1:
        # One process per GPU
        processes = []
        for gpu_id in data_div:
            p = multiprocessing.Process(
                target=_segmentation_thread,
                args=(
                    model_path,
                    data_div[gpu_id],
                    output_directory,
                    gpu_id,
                    test_time_augmentation,
                    overwrite,
                    processing_apix,
                    postprocessing_sigma,
                    batch_size,
                    n_workers,
                    center,
                    tile_size,
                    overlap,
                    data_apix,
                    z_stride,
                    xla,
                    output_format
                ),
            )
            processes.append(p)
            p.start()

        _join_workers(processes)
        if any(p.exitcode != 0 for p in processes):
            sys.exit(1)
    else:
        # Single process using all GPUs (gpu_id is a comma-separated list)
        gpu_id_str = ",".join(str(n) for n in gpus)
        _segmentation_thread(
            model_path,
            all_data_paths,
            output_directory,
            gpu_id_str,
            test_time_augmentation,
            overwrite,
            processing_apix,
            postprocessing_sigma,
            batch_size,
            n_workers,
            center,
            tile_size,
            overlap,
            data_apix,
            z_stride,
            xla,
            output_format
        )


def print_available_model_architectures():
    model = SEModel(no_glfw=True)
    model.load_models()

    first_col = [f"index: {j} (-a {j})" for j in range(len(SEModel.AVAILABLE_MODELS))]
    col_width = max(len(text) for text in first_col) + 2

    for j, key in enumerate(SEModel.AVAILABLE_MODELS):
        print(f"{first_col[j]:<{col_width}}architecture name: {key}")


def resolve_model_architecture(architecture):
    # Resolve the -a / --model_architecture argument (an integer index OR a model title) to the
    # integer index into SEModel.AVAILABLE_MODELS that the rest of the code expects.
    # Returns None for None (keeps the default-architecture behaviour). Exits non-zero if it can't resolve.
    if architecture is None:
        return None
    if not SEModel.MODELS_LOADED:
        SEModel.load_models()
    n = len(SEModel.AVAILABLE_MODELS)

    # an integer index (either an int or an all-digit string)
    if isinstance(architecture, int) or (isinstance(architecture, str) and architecture.strip().lstrip('-').isdigit()):
        index = int(architecture)
        if 0 <= index < n:
            return index
        print(f"Error: model architecture index {index} is out of range (valid indices: 0 - {n - 1}).")
        print_available_model_architectures()
        exit(1)

    # a model title; match case-insensitively, treating '-', '_' and whitespace as equivalent
    def normalize(text):
        return " ".join(str(text).replace("_", " ").replace("-", " ").split()).lower()

    target = normalize(architecture)
    for j, title in enumerate(SEModel.AVAILABLE_MODELS):
        if normalize(title) == target:
            return j

    print(f"Error: could not find a model architecture matching '{architecture}'.")
    print_available_model_architectures()
    exit(1)


def train_model(training_data, output_directory, architecture=None, epochs=400, batch_size=32, negatives=0.0, model_path='', gpus="0", parallel=1, rate=1e-3, name="Unnamed model", extra_augmentations=False, filament=None, xla=None, cache=None):
    from tensorflow.keras.callbacks import Callback

    architecture = resolve_model_architecture(architecture)

    class CheckpointCallback(Callback):
        """Saves the model whenever an epoch is the best so far. 'Best' is the highest F1 of the
        epoch's precision and recall; ties, and models without those metrics, fall back to the
        lowest loss. The raw epoch loss is a poor ranking signal: on a plateau it mostly reflects
        how many all-negative batches the epoch drew, and it can drop while recall collapses."""

        def __init__(self, se_model, path):
            super().__init__()
            self.se_model = se_model
            self.path = path
            self.best_score = None

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            loss, p, r = logs.get('loss'), logs.get('precision'), logs.get('recall')
            if loss is None:
                return
            f1 = 2.0 * p * r / (p + r) if (p is not None and r is not None and (p + r) > 0) else 0.0
            score = (float(f1), -float(loss))
            if self.best_score is None or score > self.best_score:
                self.best_score = score
                self.se_model.save(self.path)

    # training_data may be a single path or several; multiple .scnt files are pooled during training.
    if isinstance(training_data, (list, tuple)):
        training_data_paths = list(training_data)
    else:
        training_data_paths = [training_data]
    training_data_paths = [p if os.path.isabs(p) else os.path.join(os.getcwd(), p) for p in training_data_paths]
    if not os.path.isabs(output_directory):
        output_directory = os.path.join(os.getcwd(), output_directory)
    os.makedirs(output_directory, exist_ok=True)
    if model_path and not os.path.isabs(model_path):
        model_path = os.path.join(os.getcwd(), model_path)
    if len(training_data_paths) == 1:
        print(f"training data: {training_data_paths[0]}")
    else:
        print(f"training data ({len(training_data_paths)} files, samples pooled):")
        for p in training_data_paths:
            print(f"  {p}")
    print(f"output directory: {output_directory}")
    model = SEModel(no_glfw=True)
    model.load_models()
    model.title = name
    if model_path:
        # continue from a saved model. load() overwrites title too, so re-apply -name if given.
        print(f"continuing training from {model_path}")
        model.load(model_path)
        if name != "Unnamed model":
            model.title = name
        print(f"  architecture: {model.get_model_title()}, box {model.box_size}-{model.model_depth}, {model.apix:.1f} A/px")
    elif architecture is None:
        model.model_enum = SEModel.DEFAULT_MODEL_ENUM
        print(f"using default model architecture: {SEModel.AVAILABLE_MODELS[SEModel.DEFAULT_MODEL_ENUM]}")
    else:
        model.model_enum = architecture
        print(f"using model architecture {architecture}: {SEModel.AVAILABLE_MODELS[architecture]}")

    model.train_data_path = training_data_paths if len(training_data_paths) > 1 else training_data_paths[0]
    model.epochs = epochs
    model.batch_size = batch_size
    model.excess_negative = int((100 * negatives) - 100)
    model.filament_diameter = filament
    # recorded in the model's training history (inside the .scnm), together with per-epoch metrics
    model.train_command = shlex.join([os.path.splitext(os.path.basename(sys.argv[0]))[0]] + sys.argv[1:])

    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    file_path = os.path.join(output_directory, f"{model.title}{cfg.filetype_semodel}")
    checkpoint_callback = CheckpointCallback(model, file_path)
    # train() spawns a worker thread; the strategy scope must be entered inside that thread
    # (in _train, around build/compile/fit), not here. Wrapping the thread-spawning train()
    # call did nothing for the off-thread fit, and on the -m path clear_session() ran inside
    # the scope and emptied TF's strategy stack -> IndexError on scope exit.
    strategy = tf.distribute.MirroredStrategy() if parallel and multi_gpu_supported() else None
    model.train(rate=rate, external_callbacks=[checkpoint_callback], extra_augmentations=extra_augmentations, strategy=strategy, xla=xla, cache=cache)

    while model.background_process_train.progress < 1.0:
        time.sleep(0.2)
    model.background_process_train.thread.join(timeout=120.0)   # let the training thread finish (its last save included)

    # reload the best checkpoint's weights, but keep the in-memory training history: the
    # checkpoint's copy stops at the best epoch, the in-memory one covers the whole session.
    training_history = model.training_history
    model.load(file_path)
    model.training_history = training_history
    model.toggle_inference()
    model.save(file_path)
    print(f"\nDone training {file_path}")


def convert_model(model_path, output_path=None):
    """Re-save a model in the Keras 2 format. A model saved in the Keras 3 format holds a model description that
    Keras 2 cannot parse; new Ais rebuilds the architecture in that case, but older Ais cannot."""
    import tempfile
    from Ais.core.keras_compat import KERAS_VERSION

    output_path = os.path.abspath(output_path or model_path)
    model = SEModel(no_glfw=True)
    model.load(model_path)
    if model.model is None:
        exit(1)   # load() printed why
    # save() names the files inside the archive after the output file; write it beside the output, then move it
    # into place, so a failed save never leaves a partial file (or, in place, destroys the input)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output_path)) as temp_dir:
        temp_path = os.path.join(temp_dir, os.path.basename(output_path))
        if model.save(temp_path) is False:
            print(f"Error: Ais cannot write this model in the Keras 2 format with Keras {KERAS_VERSION}. Run ais convert with "
                  f"Keras 2: TensorFlow 2.15 or older, or tf-keras=={tf.__version__.rsplit('.', 1)[0]}.* with TF_USE_LEGACY_KERAS=1.")
            exit(1)
        os.replace(temp_path, output_path)
    print(f"Saved {output_path} in the Keras 2 format.")


def _pick_tomo(tomo_path, output_path, margin, threshold, binning, spacing, size, spacing_px, size_px, verbose, filament=False, filament_length=500.0, filament_length_px=None, centroid=False, min_particles=0, twist_per_sample=0.0, orient=None, orient_sign='z'):
    # find right values for spacing and size.
    voxel_size = mrcfile.open(tomo_path, permissive=True, header_only=True).voxel_size.x
    if voxel_size == 0.0:
        print(f"warning: {tomo_path} has voxel size 0.0")
        voxel_size = 10.0
    if spacing_px is None:
        min_spacing = spacing / 10.0
    else:
        min_spacing = spacing_px * voxel_size / 10.0

    if size_px is None:
        min_size = size / 1000.0
    else:
        min_size = size_px * (voxel_size / 10.0)**3

    if filament_length_px is None:
        filament_length = filament_length / 10.0
    else:
        filament_length = filament_length_px * (voxel_size / 10.0)

    if filament:
        from Ais.core.filaments import pick_filament
        return pick_filament(mrcpath=tomo_path, out_path=output_path, margin=margin, threshold=threshold, binning=binning, spacing_nm=min_spacing, size_nm=min_size, pixel_size=voxel_size / 10.0, min_length=filament_length, twist_per_sample=twist_per_sample)
    else:
        from Ais.core.util import pick_particles
        return pick_particles(mrcpath=tomo_path, out_path=output_path, margin=margin, threshold=threshold, binning=binning, min_spacing=min_spacing, min_size=min_size, pixel_size=voxel_size / 10.0, verbose=verbose, centroid=centroid, min_particles=min_particles, orient=orient, orient_sign=orient_sign)


def _clr_print(txt, clr):
    colors = {
        "none": "\033[37m",
        "few": "\033[33m",
        "mid": "\033[36m",
        "many": "\033[32m",
        "red": "\033[31m"
    }
    print(f"{colors[clr]}{txt}\033[0m")


class _PickDisplay:
    """Live multi-line console region for `ais pick`: a tqdm-style progress bar over the tomograms,
    a 'particles found' line, and a histogram of particles per tomogram - rewritten in place with
    ANSI cursor moves, like _ScanDisplay (and using tqdm's own format_meter for the bar, so the two
    commands look identical). Counts arrive from the worker processes over a queue.
    Non-TTY: prints the final block once instead of animating."""

    NBINS = 6
    RELOCK = 25   # tomograms the axis must stay too roomy before it is allowed to shrink

    def __init__(self, total, filament=False, min_particles=0, live=True):
        self.enabled = total > 0
        self.total = max(1, total)
        self.filament = filament
        self.min_particles = min_particles
        self.n = 0
        self.particles = 0
        self.filaments = 0
        self.tomos = 0        # tomograms with at least one particle
        self.below = 0        # tomograms under --min-particles (no .star written)
        self.counts = []      # particles per tomogram, for the histogram
        self.lo = 0           # histogram axis: first bin edge
        self.step = 0         # histogram bin width; 0 until enough tomograms to choose one
        self._scaled_at = 0   # self.n when the axis last changed (shrink cooldown)
        self.tty = sys.stdout.isatty() and live   # --verbose keeps the per-tomogram lines instead
        self.nlines = 2 + self.NBINS
        self.t0 = time.time()
        self._drawn = False
        self._last = 0.0
        try:
            from tqdm.utils import _supports_unicode
            self.ascii = not _supports_unicode(sys.stdout)
        except Exception:
            self.ascii = 'utf' not in ((getattr(sys.stdout, 'encoding', '') or '').lower())

    @staticmethod
    def _ncols():
        return max(20, shutil.get_terminal_size(fallback=(100, 24)).columns - 1)

    @staticmethod
    def _nice_step(x):
        # round a bin width up to 1, 2 or 5 x 10^k so the histogram edges stay readable
        if x <= 1:
            return 1
        e = math.floor(math.log10(x))
        f = x / 10 ** e
        for m in (1, 2, 5):
            if f <= m:
                return max(1, int(m * 10 ** e))
        return max(1, int(10 ** (e + 1)))

    def _bar_line(self, ncols):
        from tqdm import tqdm as _tqdm
        return _tqdm.format_meter(self.n, self.total, time.time() - self.t0, ncols=ncols,
                                  prefix='picking', unit='tomo', ascii=self.ascii)

    def _count_line(self, ncols):
        unit = 'tomogram' if self.tomos == 1 else 'tomograms'
        if self.filament:
            txt = f"{self.particles} coordinates in {self.filaments} filaments, in {self.tomos} {unit}"
        else:
            txt = f"{self.particles} particles in {self.tomos} {unit}"
        if self.below:
            txt += f"  ({self.below} below --min-particles)"
        if len(txt) > ncols:
            ell = '...' if self.ascii else '…'
            txt = txt[:max(0, ncols - len(ell))] + ell
        return f"\033[96m{txt}\033[0m"

    def _rescale(self):
        if len(self.counts) < 3:
            return
        lo_p = float(np.percentile(self.counts, 5))
        hi_p = float(np.percentile(self.counts, 95))
        if hi_p <= 0:                          # nearly everything empty: fall back to the few hits
            hi_p = float(max(self.counts))
        if hi_p <= 0:
            return
        if self.step:
            span = self.NBINS * self.step
            fits = self.lo <= lo_p and hi_p <= self.lo + span
            if fits and ((hi_p - lo_p) >= 0.35 * span or self.n - self._scaled_at < self.RELOCK):
                return
        step = self._nice_step((hi_p - lo_p) / self.NBINS)
        lo = int(math.floor(lo_p / step) * step)
        if lo <= step:                         # close enough to zero - anchor there
            lo = 0
        if (lo, step) != (self.lo, self.step):
            self.lo, self.step = lo, step
            self._scaled_at = self.n

    def _hist_lines(self, ncols):
        # always NBINS lines, so the live region keeps a fixed height
        if not self.step:
            return [""] * self.NBINS
        hist = [0] * self.NBINS
        for c in self.counts:
            hist[min(self.NBINS - 1, max(0, int((c - self.lo) // self.step)))] += 1
        peak = max(hist)
        edges = [self.lo + i * self.step for i in range(self.NBINS)]
        ew = len(str(edges[-1] + self.step))
        lw = 2 * ew + 1
        cw = len(str(peak))
        sep = '|' if self.ascii else '│'
        barw = max(4, min(40, ncols - (lw + 2 + cw + 2)))
        labels = [f"{edges[i]:>{ew}}-{edges[i + 1]:>{ew}}" for i in range(self.NBINS - 1)]
        labels.append(f"{str(edges[-1]) + '+':>{lw}}")            # outer bins hold the tails
        if self.lo:
            labels[0] = f"{'<' + str(edges[1]):>{lw}}"
        lines = []
        for label, h in zip(labels, hist):
            fill = barw * h / peak
            if self.ascii:
                bar = '#' * int(round(fill))
            else:
                frac = int((fill - int(fill)) * 8)
                bar = '█' * int(fill) + (' ▏▎▍▌▋▊▉'[frac] if frac else '')
            lines.append(f"\033[90m {label} {sep}{bar:<{barw}} {h:>{cw}}\033[0m")
        return lines

    def _render(self):
        ncols = self._ncols()
        out = f"\033[{self.nlines}A" if self._drawn else ""
        for ln in [self._bar_line(ncols), self._count_line(ncols)] + self._hist_lines(ncols):
            out += "\033[2K" + ln + "\n"
        sys.stdout.write(out); sys.stdout.flush()
        self._drawn = True
        self._last = time.time()

    def add(self, n_particles, n_filaments):
        self.n += 1
        self.counts.append(n_particles)
        if n_particles < self.min_particles:
            self.below += 1
        else:
            self.particles += n_particles
            self.filaments += n_filaments
            if n_particles:
                self.tomos += 1
        self._rescale()
        if self.enabled and self.tty:
            self._render()

    def tick(self):
        # keep elapsed / eta moving while waiting on the workers
        if self.enabled and self.tty and self._drawn and time.time() - self._last > 0.25:
            self._render()

    def finish(self):
        if not self.enabled:
            return
        if self.tty:
            self._render()
        else:
            ncols = self._ncols()
            print(self._bar_line(ncols))
            print(self._count_line(ncols))
            for ln in self._hist_lines(ncols):
                if ln:
                    print(ln)


def _picking_thread(data_paths, output_directory, margin, threshold, binning, spacing, size, spacing_px, size_px, process_id, verbose, filament=False, filament_length=500.0, filament_length_px=None, centroid=False, min_particles=0, twist_per_sample=0.0, orient=None, orient_sign='z', queue=None, quiet=False):
    try:
        for j, p in enumerate(data_paths):
            out_path = os.path.join(output_directory, os.path.splitext(os.path.basename(p))[0]+"_coords.star")
            n_particles, n_filaments = _pick_tomo(p, out_path, margin, threshold, binning, spacing, size, spacing_px, size_px, verbose, filament, filament_length, filament_length_px, centroid, min_particles, twist_per_sample, orient, orient_sign)

            if queue is not None:
                queue.put((n_particles, n_filaments))
            if quiet:
                continue

            if n_particles < min_particles:
                _clr_print(
                    f"{j + 1}/{len(data_paths)} (process {process_id}) - {n_particles} {'particles' if not filament else f'coordinates in {n_filaments} filaments'} in {os.path.basename(p)}", 'red')
                continue

            clr = 'none'
            if 0 < n_particles < 10:
                clr = 'few'
            elif 10 <= n_particles < 50:
                clr = 'mid'
            elif n_particles >= 50:
                clr = 'many'
            _clr_print(f"{j+1}/{len(data_paths)} (process {process_id}) - {n_particles} {'particles' if not filament else f'coordinates in {n_filaments} filaments'} in {os.path.basename(p)}", clr)
    except KeyboardInterrupt:
        pass


def _read_subset_txt(subset_path):
    """Read a Pom-style subset .txt file and return a set of bare tomogram names."""
    names = set()
    with open(subset_path) as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            base = entry.replace('\\', '/').rsplit('/', 1)[-1]
            if is_volume(base):
                base = os.path.splitext(base)[0]
            names.add(base)
    return names


def dispatch_parallel_pick(target, data_directory, output_directory, margin, threshold, binning, spacing, size, parallel=1, spacing_px=None, size_px=None, verbose=False, pom_capp_config="", filament=False, filament_length=500.0, centroid=False, min_particles=0, twist_per_sample=0.0, subset=None, orient=None, orient_sign='z'):
    data_directory = os.path.abspath(data_directory)
    output_directory = os.path.abspath(output_directory)

    os.makedirs(output_directory, exist_ok=True)
    all_data_paths = one_per_stem(glob_volumes(os.path.join(data_directory, f"*__{target}.mrc")))

    if subset is not None:
        subset_names = _read_subset_txt(subset)
        n_before = len(all_data_paths)
        all_data_paths = [p for p in all_data_paths if os.path.basename(p).split(f'__{target}')[0] in subset_names]
        print(f'Subset {os.path.basename(subset)}: {len(all_data_paths)}/{n_before} segmented volumes matched.')

    pom_capp_info_str = ""
    if pom_capp_config:
        with open(pom_capp_config, 'r') as f:
            config = json.load(f)
            subsets = config.get('subsets', ['all'])
            subsets = ['all'] if not subsets else subsets
            if not 'all' in subsets:
                all_data_paths = []
                for s in subsets:
                    subset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(pom_capp_config))), 'subsets', f'{s}.json')
                    with open(subset_path, 'r') as sf:
                        subset = json.load(sf)['tomos']
                        print(subset)
                        for t in subset:
                            seg_path = os.path.join(data_directory, f"{t}__{target}.mrc")
                            all_data_paths.append(find_volume(seg_path) or seg_path)


        pom_capp_info_str = f"in selected Pom subsets: {', '.join(subsets)}"
    print(f'Found {len(all_data_paths)} files with pattern {os.path.join(data_directory, f"*__{target}.mrc")} (or .zarr) {pom_capp_info_str}. Picking in {"blob" if not filament else "filament"} mode.')
    data_div = {p_id: list() for p_id in range(parallel)}
    for p_id, data_path in zip(itertools.cycle(range(parallel)), all_data_paths):
        data_div[p_id].append(data_path)

    # live progress bar + counts in the parent; workers report every tomogram over a queue and stay
    # quiet. With --verbose they keep printing their per-tomogram lines instead.
    from queue import Empty
    live = sys.stdout.isatty() and not verbose
    disp = _PickDisplay(len(all_data_paths), filament=filament, min_particles=min_particles, live=live)
    result_queue = multiprocessing.Queue()

    processes = []
    try:
        for p_id in data_div:
            p = multiprocessing.Process(target=_picking_thread,
                                        args=(data_div[p_id], output_directory, margin, threshold, binning, spacing, size, spacing_px, size_px, p_id, verbose, filament, filament_length, None, centroid, min_particles, twist_per_sample, orient, orient_sign, result_queue, live))
            processes.append(p)
            p.start()

        while any(p.is_alive() for p in processes):
            try:
                disp.add(*result_queue.get(timeout=0.25))
            except Empty:
                disp.tick()
        while disp.n < len(all_data_paths):   # results still in flight after the last worker exited
            try:
                disp.add(*result_queue.get(timeout=0.5))
            except Empty:
                break

        for p in processes:
            p.join()
        disp.finish()
    except KeyboardInterrupt:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1)


def _find_flavours(tomo_path):
    """this method is specific to the easymode development environment and shouldn't be called by end users"""
    flavours = {}
    stem = os.path.splitext(os.path.basename(tomo_path))[0]
    # Annotated (cryocare) volumes are kept flat in <easymode>/volumes_cryocare/, so
    # the easymode root is two levels up from the annotated tomogram.
    base = os.path.dirname(os.path.dirname(tomo_path))   # .../easymode

    # isonet and deepdewedge: flat alongside the cryocare volumes (each covers only part of the set)
    for flavour, folder in (('x_iso', 'volumes_isonet'), ('x_ddw', 'volumes_ddw')):
        path = os.path.join(base, folder, stem + '.mrc')
        if os.path.exists(path):
            flavours[flavour] = path

    # raw: datasets/{dataset}/warp_tiltseries/reconstruction/{stem}.mrc, with the even and odd
    # half-set reconstructions in its even/ and odd/ subfolders (only some datasets have those).
    # The dataset name isn't in the flat cryocare path - resolve it via the dataset_contents.json
    # index (written by datasets/scan_dataset_contents.py).
    index_path = os.path.join(base, 'datasets', 'dataset_contents.json')
    if os.path.exists(index_path):
        with open(index_path, 'r') as jf:
            dataset_tomo_map = json.load(jf)
        for dataset, tomos in dataset_tomo_map.items():
            if dataset.startswith('_'):
                continue
            if stem + '.mrc' in tomos:
                recon = os.path.join(base, 'datasets', dataset, 'warp_tiltseries', 'reconstruction')
                for flavour, sub in (('x_raw', ''), ('x_even', 'even'), ('x_odd', 'odd')):
                    path = os.path.join(recon, sub, stem + '.mrc')
                    if os.path.exists(path):
                        flavours[flavour] = path
                break

    return flavours


class _ScanDisplay:
    """Live multi-line console region for `ais extract` scanning: a tqdm-style progress bar over
    the annotated tomograms plus one in-place 'boxes found' line per feature, rewritten with ANSI
    cursor moves (this module already uses ANSI colour). The bar string is produced by tqdm's own
    format_meter() so it matches the extraction bar exactly (same glyphs, %, it/s, elapsed<eta).
    Non-TTY: prints one summary at the end instead of animating."""

    def __init__(self, total, features, annotated_flavour):
        self.total = max(1, total)
        self.features = list(features)
        self.main = annotated_flavour
        self.namew = max((len(f) for f in self.features), default=0)
        self.n = 0
        self.box = {f: 0 for f in self.features}
        self.tomos = {f: 0 for f in self.features}
        self.flav = {f: Counter() for f in self.features}
        self.tty = sys.stdout.isatty()
        self.nlines = 1 + len(self.features)
        self.t0 = time.time()
        self._drawn = False
        self._last_draw = 0.0
        # format_meter() defaults to Unicode block glyphs; fall back to ASCII when the stream
        # can't encode them (matches how the tqdm object behaves on a non-UTF console).
        try:
            from tqdm.utils import _supports_unicode
            self.ascii = not _supports_unicode(sys.stdout)
        except Exception:
            self.ascii = 'utf' not in ((getattr(sys.stdout, 'encoding', '') or '').lower())

    @staticmethod
    def _ncols():
        return max(20, shutil.get_terminal_size(fallback=(100, 24)).columns - 1)

    def _bar_line(self, ncols):
        from tqdm import tqdm as _tqdm
        return _tqdm.format_meter(self.n, self.total, time.time() - self.t0, ncols=ncols,
                                  prefix='scanning tomograms', unit='tomo', ascii=self.ascii)

    def _feat_line(self, f, ncols):
        unit = 'tomogram' if self.tomos[f] == 1 else 'tomograms'
        txt = f"{f + ':':<{self.namew + 1}} {self.box[f]:>7} boxes found in {self.tomos[f]} {unit}"
        extras = sorted(k for k in self.flav[f] if k != self.main)
        if extras:
            parts = [f"{self.main} {self.flav[f][self.main]}"] + [f"{k} {self.flav[f][k]}" for k in extras]
            txt += f"  (flavours: {', '.join(parts)})"
        if len(txt) > ncols:
            ell = '...' if self.ascii else '…'
            txt = txt[:max(0, ncols - len(ell))] + ell
        return f"\033[96m{txt}\033[0m"

    def _render(self):
        ncols = self._ncols()
        out = f"\033[{self.nlines}A" if self._drawn else ""
        for ln in [self._bar_line(ncols)] + [self._feat_line(f, ncols) for f in self.features]:
            out += "\033[2K" + ln + "\n"
        sys.stdout.write(out); sys.stdout.flush()
        self._drawn = True

    def start_tomo(self):
        self.n += 1
        if self.tty:
            now = time.time()
            if now - self._last_draw < 0.1 and self.n < self.total:
                return
            self._last_draw = now
            self._render()

    def add(self, feature, nboxes, flavours):
        self.box[feature] += nboxes
        self.tomos[feature] += 1
        for fl in flavours:
            self.flav[feature][fl] += nboxes

    def finish(self):
        if self.tty:
            self._render()
        else:
            ncols = self._ncols()
            print(self._bar_line(ncols))
            for f in self.features:
                print(self._feat_line(f, ncols))


def _collect_scns(inputs):
    """Expand -d inputs (directories, glob patterns, or .scns files) into (dirs, .scns paths).
    Patterns are globbed here too, since Windows shells don't expand '*/denoised'."""
    if isinstance(inputs, str):
        inputs = [inputs]
    dirs, scns, seen = [], [], set()
    for entry in inputs:
        matches = sorted(glob.glob(entry)) if any(c in entry for c in '*?[') else [entry]
        for m in matches:
            if os.path.isdir(m):
                dirs.append(m)
                found = sorted(glob.glob(os.path.join(m, "*.scns")))
            elif m.endswith(".scns") and os.path.isfile(m):
                found = [m]
            else:
                found = []
            for s in found:
                key = os.path.abspath(s)
                if key not in seen:
                    seen.add(key)
                    scns.append(s)
    return dirs, scns


def _resolve_tomogram(stored_path, annotation, data_dirs):
    """Find the tomogram a .scns refers to. Tries the stored path, then progressively shorter
    trailing parts of it (longest first) relative to the current directory, the .scns directory
    and its parents, and the -d directories. This handles .scns files that were moved away from
    their tomograms, relative paths, and paths saved on another machine / mount (e.g. Z:\\ vs /cifs)."""
    if os.path.isfile(stored_path):
        return stored_path
    parts = [p for p in stored_path.replace('\\', '/').split('/') if p and not p.endswith(':')]
    if not parts:
        return None
    scns_dir = os.path.dirname(os.path.abspath(annotation))
    bases = [scns_dir, os.getcwd()]
    d = scns_dir
    while os.path.dirname(d) != d:
        d = os.path.dirname(d)
        bases.append(d)
    bases += [os.path.abspath(x) for x in data_dirs]
    bases = list(dict.fromkeys(bases))
    for k in range(len(parts), 0, -1):
        suffix = os.path.join(*parts[-k:])
        for base in bases:
            candidate = os.path.join(base, suffix)
            if os.path.isfile(candidate):
                return candidate
    return None


def extract_training_data(features, data_directory, output_directory, box_size, box_depth, exclude=None, merge=False, coordinates=False, apix=10.0, easymode=False):
    import tempfile, shutil, signal, threading
    staging_root = None
    if not coordinates:
        # staged next to the output: the system temp dir can be small or RAM-backed
        os.makedirs(output_directory, exist_ok=True)
        try:
            staging_root = tempfile.mkdtemp(prefix='scnt_extract_tmp_', dir=output_directory)
        except OSError:
            staging_root = tempfile.mkdtemp(prefix='scnt_extract_')

    def _terminated(signum, frame):   # e.g. a cluster job being cancelled: exit through the finally below
        raise SystemExit(128 + signum)
    in_main = threading.current_thread() is threading.main_thread()   # signal handlers can only be set there
    previous = signal.signal(signal.SIGTERM, _terminated) if in_main else None
    try:
        _extract_training_data(features, data_directory, output_directory, box_size, box_depth, exclude,
                               merge, coordinates, apix, easymode, staging_root)
    finally:
        if in_main:
            signal.signal(signal.SIGTERM, previous)
        if staging_root is not None:
            shutil.rmtree(staging_root, ignore_errors=True)


def _extract_training_data(features, data_directory, output_directory, box_size, box_depth, exclude, merge, coordinates, apix, easymode, staging_root):
    import pickle, shutil
    import starfile, pandas as pd
    import Ais.core.se_scnt as se_scnt
    from tqdm import tqdm
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor, as_completed

    MERGED_GROUP = "__merged__"
    # for any slab (box_depth > 1) store 4 extra slices top & bottom, so 3D training can jitter the
    # annotated slice's Z-position within the box (breaks the "only the centre slice is learned"
    # failure mode). box_depth stays the MODEL depth; the .scnt just carries the extra context.
    Z_JITTER = 16 if box_depth > 1 else 0   # +-8: every output position of a 16-slab gets the annotated slice
    stored_depth = box_depth + Z_JITTER
    data_dirs, annotated_tomograms = _collect_scns(data_directory)
    if not annotated_tomograms:
        print(f'no .scns files found in {" ".join(data_directory) if isinstance(data_directory, (list, tuple)) else data_directory}')
        return

    excluded_files = []
    excluded_patterns = []
    if exclude is not None:
        for e in exclude:
            if e.endswith('.txt'):
                with open(e) as f:
                    excluded_files.extend([line.strip() for line in f if line.strip()])
            elif '*' in e:
                excluded_files.extend(glob.glob(e))
                p = os.path.basename(e)
                root, ext = os.path.splitext(p)
                if ext and '*' not in ext:
                    p = root
                excluded_patterns.append(p)
            else:
                excluded_files.append(e)
    excluded_files = [os.path.basename(os.path.splitext(f)[0]) for f in excluded_files]

    def _is_excluded(stem):
        return stem in excluded_files or any(fnmatch.fnmatch(stem, p) for p in excluded_patterns)

    print(f'scanning {len(annotated_tomograms)} annotated tomograms for {len(features)} features...')

    coord_rows = {f: [] for f in features} if coordinates else None
    tasks = []                                   # one task per box (for parallel extraction)
    feature_box_count = {f: 0 for f in features}
    notes = []                                   # warnings/info, emitted below the live region
    disp = _ScanDisplay(len(annotated_tomograms), features, se_scnt.DEFAULT_ANNOTATED_FLAVOUR)
    apix = float(apix)   # target pixel size for the extracted boxes (written to header + filename)

    def _scan_one(annotation):
        w_notes, w_adds, w_tasks, w_coords = [], [], [], []
        stem = os.path.splitext(os.path.basename(annotation))[0]
        if _is_excluded(stem):
            w_notes.append('\033[38;5;208m' + f'{os.path.basename(annotation)} - excluded' + '\033[0m')
            return w_notes, w_adds, w_tasks, w_coords

        try:
            with open(annotation, 'rb') as pf:
                se_frame = pickle.loads(pf.read())   # one sequential read; the unpickler would issue many small ones
        except Exception as e:
            w_notes.append(f"error loading {os.path.basename(annotation)}: {e}")
            return w_notes, w_adds, w_tasks, w_coords

        tomo_stem = os.path.splitext(os.path.basename(se_frame.path.replace('\\', '/')))[0]
        if _is_excluded(tomo_stem):
            w_notes.append('\033[38;5;208m' + f'{os.path.basename(annotation)} - excluded' + '\033[0m')
            return w_notes, w_adds, w_tasks, w_coords

        tomo = _resolve_tomogram(se_frame.path, annotation, data_dirs)
        # some easymode .scns files store the isonet twin of the tomogram they were annotated on
        # (saved while the editor's dev flavour switcher was showing it); x_main is the cryocare one
        if easymode and tomo is not None and '/volumes_isonet/' in tomo.replace('\\', '/'):
            _cryo = tomo.replace('\\', '/').replace('/volumes_isonet/', '/volumes_cryocare/')
            if os.path.isfile(_cryo):
                tomo = os.path.normpath(_cryo)
        if tomo is None:
            if not coordinates:
                w_notes.append('\033[38;5;208m' + f'{os.path.basename(annotation)}: tomogram {se_frame.path} not found (also searched next to the .scns, in the -d directories, and relative to the current directory) - skipping' + '\033[0m')
                return w_notes, w_adds, w_tasks, w_coords
            tomo = se_frame.path.replace('\\', '/')   # coordinates only need the name

        tomo_mrc_name = os.path.basename(tomo).split("__")[0] + ".mrc"

        # native pixel size from this tomogram's header; each box is extracted at native scale then
        # resampled in XY to the target --apix (Z preserved, matching inference), so mixed-apix
        # tomograms land on a common grid. When native ~= target (<5%) the box is kept as-is.
        native_bs = int(box_size)
        n_slices = None
        if not coordinates:
            with mrcfile.open(tomo, header_only=True) as _mrc:
                native_apix = float(_mrc.voxel_size.x)
                n_slices = int(_mrc.header.nz)
                ydim, xdim = int(_mrc.header.ny), int(_mrc.header.nx)
            if native_apix <= 0 or abs(native_apix - 1.0) < 1e-6:
                w_notes.append('\033[38;5;208m' + f'{os.path.basename(tomo)}: header pixel size {native_apix} A/px looks unset; treating as --apix {apix:.2f} (no rescale)' + '\033[0m')
                native_apix = apix
            if abs(native_apix / apix - 1.0) >= 0.05:
                native_bs = int(round(box_size * apix / native_apix))

        if coordinates:
            for f in se_frame.features:
                if f.title not in features:
                    continue
                box_coordinates = [(z, box[0], box[1]) for z in f.boxes for box in f.boxes[z]]
                w_adds.append((f.title, len(box_coordinates), ()))
                for z, k, l in box_coordinates:
                    w_coords.append((f.title, {
                        'rlnCoordinateZ': z,
                        'rlnCoordinateY': l,
                        'rlnCoordinateX': k,
                        'rlnMicrographName': tomo_mrc_name,
                    }))
            return w_notes, w_adds, w_tasks, w_coords

        flavour_paths = None

        for f in se_frame.features:
            if f.title not in features:
                continue
            ann_bs = getattr(f, 'box_size', native_bs)
            margin_per_side = max(0, (native_bs - ann_bs) // 2)   # native px; scaled with the label
            box_coordinates = [(z, b[0], b[1]) for z in f.boxes if f.boxes[z] for b in f.boxes[z]]
            if not box_coordinates:
                continue
            if flavour_paths is None:
                # x_main is the annotated (cryocare) flavour; --easymode adds any others found
                flavour_paths = {se_scnt.DEFAULT_ANNOTATED_FLAVOUR: tomo}
                if easymode:
                    flavour_paths.update(_find_flavours(tomo))
            w_adds.append((f.title, len(box_coordinates), tuple(flavour_paths.keys())))
            group = MERGED_GROUP if merge else f.title
            for z, x, y in box_coordinates:
                if z not in f.slices or f.slices[z] is None:
                    label_patch = None
                elif stored_depth > 1:   # slab label over the stored window; other annotated slices count inside their boxes
                    label_patch = se_scnt.extract_label_slab(f, z, y, x, native_bs, stored_depth, n_slices)
                else:
                    label_patch = se_scnt.extract_label(f, z, y, x, native_bs)
                box_hash = se_scnt.make_id(tomo_stem, f.title, z, y, x)
                # the label goes to disk now: kept in the task, every box's label would sit in RAM
                # until its turn (a native-scale slab label is tens of MB)
                se_scnt.write_label(os.path.join(staging_root, group, se_scnt.LABEL_DIR, box_hash + '.mrc'),
                                    label_patch, se_scnt.box_validity(y, x, native_bs, ydim, xdim),
                                    margin_per_side, box_size, apix)
                w_tasks.append({
                    'group': group,
                    'hash': box_hash,
                    'flavour_paths': dict(flavour_paths),
                    'annotated_flavour': se_scnt.DEFAULT_ANNOTATED_FLAVOUR,
                    'z': int(z), 'y': int(y), 'x': int(x),
                    'box_size': int(native_bs), 'out_box_size': int(box_size),
                    'box_depth': int(stored_depth),
                    'source': {
                        'aisTomogramName': tomo_stem,
                        'aisTomogramPath': os.path.abspath(tomo),
                        'aisBoxCoordinateZ': int(z),
                        'aisBoxCoordinateY': int(y),
                        'aisBoxCoordinateX': int(x),
                        'aisBoxSizeAnnotate': int(ann_bs),
                        'aisBoxSizeExtracted': int(box_size),
                        'aisFeatureName': f.title,
                    },
                })

        return w_notes, w_adds, w_tasks, w_coords

    n_scan_threads = max(1, min(16, len(annotated_tomograms)))   # IO-bound, so not tied to cpu_count
    scanned = [None] * len(annotated_tomograms)
    with ThreadPoolExecutor(max_workers=n_scan_threads) as pool:
        futures = {pool.submit(_scan_one, a): i for i, a in enumerate(annotated_tomograms)}
        for fut in as_completed(futures):
            scanned[futures[fut]] = fut.result()
            disp.start_tomo()
            for title, nboxes, flavours in scanned[futures[fut]][1]:
                disp.add(title, nboxes, flavours)

    # merged in input order, so the .scnt/.star contents don't depend on thread scheduling
    for w_notes, w_adds, w_tasks, w_coords in scanned:
        notes.extend(w_notes)
        tasks.extend(w_tasks)
        for title, nboxes, _ in w_adds:
            feature_box_count[title] += nboxes
        for title, row in w_coords:
            coord_rows[title].append(row)

    disp.finish()
    for note in notes:
        print(note)
    print()

    os.makedirs(output_directory, exist_ok=True)

    if coordinates:
        if merge:
            all_rows = []
            for f in features:
                for row in coord_rows[f]:
                    row['aisFeature'] = f
                    all_rows.append(row)
            df = pd.DataFrame(all_rows)
            merged_name = "_".join(features)
            out_path = os.path.join(output_directory, f'{merged_name}_coordinates.star')
            starfile.write({'particles': df}, out_path, overwrite=True)
            print(f'Wrote {len(df)} coordinates to {out_path}')
        else:
            for f in features:
                if not coord_rows[f]:
                    print(f'\033[96m{f}: 0 coordinates. Skipping.\033[0m')
                    continue
                df = pd.DataFrame(coord_rows[f])
                out_path = os.path.join(output_directory, f'{f}_coordinates.star')
                starfile.write({'particles': df}, out_path, overwrite=True)
                print(f'Wrote {len(df)} {f} coordinates to {out_path}')
        return

    if not tasks:
        print('\033[96mNo training boxes for any feature. Skipping export.\033[0m')
        return

    apix_final = apix   # boxes are resampled to the target apix, so the .scnt is at this scale
    _apix_tag = f"_{apix_final:.2f}Apx"

    # ---- dispatch: extract boxes one feature at a time, saving each feature's .scnt as soon
    # as it finishes. A single SHARED pool is reused across features (not one pool per feature)
    # so the per-feature bar + incremental save don't pay the worker-spawn cost K times. ----
    n_proc = max(1, min(16, os.cpu_count() or 1, len(tasks)))
    ctx = {'staging_root': staging_root, 'apix': apix_final}

    # per-box flavour sets, for the "(x_main N, additional flavours ...)" report
    hash_flavours = {t['hash']: tuple(t['flavour_paths'].keys()) for t in tasks}
    _main = se_scnt.DEFAULT_ANNOTATED_FLAVOUR

    def _flavour_detail(sources_dict):
        c = Counter()
        for h in sources_dict:
            for flav in hash_flavours.get(h, ()):
                c[flav] += 1
        extras = sorted(k for k in c if k != _main)
        if not extras:
            return ""
        return f" ({_main} {c.get(_main, 0)}, additional flavours {', '.join(f'{k} ({c[k]})' for k in extras)})"

    # ordered work units: (label, staging-subdir/group key, .scnt name stem, feature list, tasks)
    if merge:
        names = [f for f in features if feature_box_count[f] > 0]
        groups = [('Merged', MERGED_GROUP, "_".join(names), names, tasks)]
    else:
        groups = [(f, f, f, [f], [t for t in tasks if t['group'] == f]) for f in features]

    # each box is written once per flavour (x_main, x_iso, ...) - report the true image count
    n_images = sum(len(t['flavour_paths']) for t in tasks)
    _imgs = f" ({n_images} incl. flavours)" if n_images != len(tasks) else ""
    print('\033[96m' + f'extracting {len(tasks)} boxes{_imgs} using {n_proc} process(es)...' + '\033[0m')
    pool = None if n_proc == 1 else multiprocessing.Pool(
        processes=n_proc, initializer=se_scnt.init_extract_worker, initargs=(ctx,))
    if pool is None:
        se_scnt.init_extract_worker(ctx)
    try:
        for label, group_key, name_stem, feats_list, gtasks in groups:
            out_path = f"{box_size}x{box_size}x{box_depth}{_apix_tag}_{name_stem}.scnt"
            if not gtasks:
                print('\033[96m' + f'{label}: 0 training boxes. Skipping export.' + '\033[0m')
                continue
            if pool is None:
                stream = (se_scnt.extract_box_task(t) for t in gtasks)
            else:
                stream = pool.imap_unordered(se_scnt.extract_box_task, gtasks, chunksize=8)
            sources = {}
            for r in tqdm(stream, total=len(gtasks), desc=f'extracting {label}', unit='box'):
                if r is not None:
                    _grp, h, source = r
                    sources[h] = source
            if not sources:
                print('\033[96m' + f'{label}: 0 training boxes extracted. Skipping export.' + '\033[0m')
                continue
            print('\033[96m' + f'{label}: {len(sources)} training boxes{_flavour_detail(sources)} - saving as {out_path}' + '\033[0m')
            se_scnt.pack_staging_dir(os.path.join(staging_root, group_key),
                                     os.path.join(output_directory, out_path),
                                     apix=apix_final, features=feats_list, sources=sources,
                                     z_jitter=Z_JITTER)
            shutil.rmtree(os.path.join(staging_root, group_key), ignore_errors=True)
    except BaseException:
        if pool is not None:
            pool.terminate()   # drop the queued boxes; close() alone would wait for all of them
        raise
    finally:
        if pool is not None:
            pool.close()
            pool.join()


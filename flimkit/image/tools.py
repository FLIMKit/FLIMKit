import cv2
import os
import numpy as np
from pathlib import Path
from flimkit.formats import FLIMFile

def make_intensity_image(ptu_path, rotate_90_cw=True, save_image=False):
    ptu = FLIMFile(ptu_path, verbose=False)
    stack = ptu.raw_pixel_stack(channel=ptu.photon_channel)
    intensity = stack.sum(axis=-1)
    if rotate_90_cw:
        intensity = np.rot90(intensity, k=-1)
        print('  Rotated 90° clockwise.')
    if save_image:
        out_path = Path(ptu_path).stem + '_intensity.png'
        normed = cv2.normalize(intensity.astype(np.float32), None, 0, 255,
                               cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(out_path, normed)
        print(f'  Saved intensity image: {out_path}')
    return intensity

def make_cell_mask(intensity_image, save_mask=False, path=None, name=None,
                   flow_threshold=0.5, cellprob_threshold=0.0, resize_to=224,
                   gpu=True, return_labels=False, diameter=None):
    try:
        from cellpose import models as cp_models
    except ImportError:
        raise ImportError("cellpose is not installed - pip install 'cellpose>=3.0'")
    if isinstance(intensity_image, (str, Path)):
        img = cv2.imread(str(intensity_image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Could not read image: {intensity_image}')
    elif isinstance(intensity_image, np.ndarray):
        img = intensity_image
    else:
        raise TypeError(f'Expected file path or ndarray, got {type(intensity_image)}')
    if img.ndim != 2:
        raise ValueError(f'Expected 2-D array, got shape {img.shape}')
    orig_h, orig_w = img.shape
    lo, hi = np.percentile(img, [1, 99])
    span = float(hi - lo) if hi != lo else 1.0
    img_u8 = (np.clip((img.astype(np.float64) - lo) / span, 0.0, 1.0) * 255).astype(np.uint8)
    if resize_to is not None and (orig_h != resize_to or orig_w != resize_to):
        img_input = cv2.resize(img_u8, (resize_to, resize_to), interpolation=cv2.INTER_LINEAR)
    else:
        img_input = img_u8
    model = cp_models.CellposeModel(gpu=gpu)
    labels, _, _ = model.eval(
        img_input,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        normalize={'tile_norm_blocksize': 0},
    )
    labels = labels.astype(np.int32)
    if resize_to is not None and (orig_h != resize_to or orig_w != resize_to):
        labels = cv2.resize(labels, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    mask_bool = labels > 0
    if save_mask and path is not None:
        out_path = str(Path(path).with_suffix('')) + '_cell_mask.png'
        cv2.imwrite(out_path, mask_bool.astype(np.uint8) * 255)
        print(f'  Saved cell mask: {out_path}')
    return labels if return_labels else mask_bool

def cellpose_model_path():
    import inspect
    from cellpose import models
    name = inspect.signature(models.CellposeModel.__init__).parameters['pretrained_model'].default
    return os.fspath(models.MODEL_DIR.joinpath(name)), models._MODEL_URL + name

def download_cellpose_model(progress=None, cancel_event=None, chunk=1 << 20):
    import urllib.request
    path, url = cellpose_model_path()
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + '.part'
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, 'wb') as fh:
            total = int(r.headers.get('Content-Length') or 0)
            done = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                block = r.read(chunk)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                if progress:
                    progress(done, total)
        if total and done != total:
            raise RuntimeError(f'the download stopped at {done} of {total} bytes, so the model was not saved')
        os.replace(part, path)
        return path
    finally:
        if os.path.exists(part):
            os.remove(part)

def cell_outlines(labels):
    from scipy import ndimage
    out = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        cell = np.kron((labels[sl] == i).astype(np.uint8), np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(np.pad(cell, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = (max(contours, key=cv2.contourArea).reshape(-1, 2) - 1) / 2 - 0.25 + [sl[1].start, sl[0].start]
        if len(pts) >= 3:
            out.append(pts.tolist())
    return out

def apply_intensity_threshold(intensity_image, threshold):
    return intensity_image >= threshold

def pick_intensity_threshold(intensity_image, initial=None):
    from flimkit.mpl_backend import select_backend
    select_backend()
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    img = intensity_image.astype(float)
    vmax = img.max()
    if initial is None:
        initial = max(1, int(vmax * 0.05))
    state = {'threshold': int(initial)}
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    plt.subplots_adjust(bottom=0.22)
    ax.imshow(img, cmap='gray', interpolation='nearest')
    ax.set_title(f"Intensity image  -  threshold = {state['threshold']} photons")
    ax.set_axis_off()
    overlay_rgba = np.zeros((*img.shape, 4), dtype=float)
    mask_below = img < state['threshold']
    overlay_rgba[mask_below] = [1, 0, 0, 0.35]
    overlay_im = ax.imshow(overlay_rgba, interpolation='nearest')
    n_above = int((~mask_below).sum())
    n_total = img.size
    count_text = ax.text(
        0.01, 0.01,
        f'{n_above:,}/{n_total:,} pixels kept ({100 * n_above / n_total:.1f} %)',
        transform=ax.transAxes, fontsize=9,
        color='white', backgroundcolor=(0, 0, 0, 0.5),
        verticalalignment='bottom',
    )
    ax_slider = plt.axes([0.15, 0.08, 0.65, 0.03])
    slider = Slider(ax_slider, 'Min photons', 0, max(int(vmax), 1),
                    valinit=initial, valstep=1, valfmt='%d')

    def _update(val):
        thr = int(val)
        state['threshold'] = thr
        mask_below = img < thr
        rgba = np.zeros((*img.shape, 4), dtype=float)
        rgba[mask_below] = [1, 0, 0, 0.35]
        overlay_im.set_data(rgba)
        n_above = int((~mask_below).sum())
        ax.set_title(f'Intensity image  -  threshold = {thr} photons')
        count_text.set_text(
            f'{n_above:,}/{n_total:,} pixels kept ({100 * n_above / n_total:.1f} %)'
        )
        fig.canvas.draw_idle()
    slider.on_changed(_update)
    ax_btn = plt.axes([0.40, 0.02, 0.20, 0.04])
    btn = Button(ax_btn, 'Accept', hovercolor='lightgreen')
    def _accept(event):
        plt.close(fig)
    btn.on_clicked(_accept)
    def _on_key(event):
        if event.key in ('enter', 'return'):
            plt.close(fig)
    fig.canvas.mpl_connect('key_press_event', _on_key)
    plt.show()
    chosen = state['threshold']
    print(f'  Intensity threshold selected: {chosen} photons')
    return chosen
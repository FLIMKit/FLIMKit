from __future__ import annotations
import os
import re
import json
import time
import inspect
from pathlib import Path
from typing import Optional
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, simpledialog
import numpy as np
import matplotlib
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from flimkit.utils import display
from flimkit.utils.roi import RoiManager
from flimkit.UI.roi_tools import RoiAnalysisPanel

class FOVPreviewPanel:
    def __init__(self, parent):
        self.frame = ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)
        from matplotlib.gridspec import GridSpec
        self._fig = Figure(figsize=(10, 8), dpi=100, facecolor='black')
        self._decay_visible = True
        self._display_mode = 'flim'
        gs = GridSpec(3, 3, figure=self._fig, height_ratios=[1, 0.6, 0.3], width_ratios=[1, 1, 0.05], hspace=0.38, wspace=0.15)
        self._ax_img = self._fig.add_subplot(gs[0, 0])
        self._ax_flim = self._fig.add_subplot(gs[0, 1])
        self._ax_cbar = self._fig.add_subplot(gs[0, 2])
        self._ax_decay = self._fig.add_subplot(gs[1, :])
        self._ax_resid = self._fig.add_subplot(gs[2, :], sharex=self._ax_decay)
        for _ax in (self._ax_img, self._ax_flim):
            _ax.set_facecolor('black')
        self._ax_decay.set_facecolor('white')
        self._ax_decay.tick_params(colors='white')
        self._ax_decay.xaxis.label.set_color('white')
        self._ax_decay.yaxis.label.set_color('white')
        self._ax_decay.title.set_color('white')
        self._ax_resid.set_facecolor('white')
        self._ax_resid.tick_params(colors='white')
        self._ax_resid.xaxis.label.set_color('white')
        self._ax_resid.yaxis.label.set_color('white')
        self._strip_image_axes(self._ax_img)
        self._strip_image_axes(self._ax_flim)
        self._canvas_mpl = FigureCanvasTkAgg(self._fig, master=self.frame)
        self._canvas_mpl.get_tk_widget().grid(row=0, column=0, sticky='nsew')
        self._status = tk.StringVar(value='No FOV loaded')
        ttk.Label(self.frame, textvariable=self._status, foreground='grey', font=('Courier', 8)).grid(
            row=1, column=0, sticky='w', padx=4, pady=(2, 4))
        ctrl_frame = ttk.LabelFrame(self.frame, text='FLIM Color Scale', padding=4)
        ctrl_frame.grid(row=2, column=0, sticky='ew', padx=4, pady=(0, 4))
        ctrl_frame.columnconfigure(1, weight=1)
        ctrl_frame.grid_remove()
        self._ctrl_frame = ctrl_frame
        zbar = ttk.Frame(self.frame)
        zbar.grid(row=3, column=0, sticky='ew', padx=4, pady=(0, 4))
        zbar.columnconfigure(1, weight=1)
        self._z_label = tk.StringVar(value='z 1/1')
        ttk.Label(zbar, textvariable=self._z_label, width=12).grid(row=0, column=0, sticky='w')
        self._z_slider_updating = False
        self._z_slider = ttk.Scale(zbar, from_=0, to=0, orient='horizontal',
                                   command=self._on_z_slider)
        self._z_slider.grid(row=0, column=1, sticky='ew', padx=4)
        self._zbar = zbar
        zbar.grid_remove()
        self._zstack = None
        self._series = None
        self._z_i = 0
        ttk.Label(ctrl_frame, text='τ range (ns):').grid(row=0, column=0, sticky='w')
        ttk.Label(ctrl_frame, text='Min:').grid(row=0, column=1, sticky='w', padx=(10, 2))
        self._sv_tau_min = tk.StringVar()
        ttk.Entry(ctrl_frame, textvariable=self._sv_tau_min, width=6).grid(row=0, column=2, sticky='w', padx=2)
        ttk.Label(ctrl_frame, text='Max:').grid(row=0, column=3, sticky='w', padx=(10, 2))
        self._sv_tau_max = tk.StringVar()
        ttk.Entry(ctrl_frame, textvariable=self._sv_tau_max, width=6).grid(row=0, column=4, sticky='w', padx=2)
        ttk.Button(ctrl_frame, text='Auto', width=6, command=self._auto_detect_scale).grid(row=0, column=5, sticky='w', padx=2)
        ttk.Label(ctrl_frame, text='Γ:').grid(row=1, column=0, sticky='w')
        self._sv_gamma = tk.StringVar(value='1.0')
        ttk.Entry(ctrl_frame, textvariable=self._sv_gamma, width=6).grid(row=1, column=2, sticky='w', padx=2)
        ttk.Label(ctrl_frame, text='Colormap:').grid(row=1, column=3, sticky='w', padx=(10, 2))
        self._sv_cmap = tk.StringVar(value='viridis')
        self._cmap_combo = ttk.Combobox(ctrl_frame, textvariable=self._sv_cmap,
                                 state='readonly', width=10)
        self._cmap_combo.grid(row=1, column=4, sticky='w', padx=2)
        self._cmap_combo['values'] = list(display.COLORMAPS.keys())
        ttk.Button(ctrl_frame, text='Update', width=8, command=self._on_update_display).grid(row=1, column=5, sticky='w', padx=2)
        self._bv_show_decay = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl_frame, text='Show Decay Plot',
                        variable=self._bv_show_decay,
                        command=self._toggle_decay).grid(
            row=2, column=0, columnspan=3, sticky='w', pady=(4, 0))
        self._sv_display_mode = tk.StringVar(value='flim')
        dm_frame = ttk.Frame(ctrl_frame)
        dm_frame.grid(row=2, column=3, columnspan=3, sticky='w', pady=(4, 0))
        ttk.Label(dm_frame, text='View:').pack(side='left', padx=(0, 4))
        ttk.Radiobutton(dm_frame, text='FLIM', variable=self._sv_display_mode,
                        value='flim', command=self._on_display_mode_changed).pack(side='left')
        ttk.Radiobutton(dm_frame, text='Intensity', variable=self._sv_display_mode,
                        value='intensity', command=self._on_display_mode_changed).pack(side='left')
        self._sv_tau_weighting = tk.StringVar(value='amplitude')
        wt_frame = ttk.Frame(ctrl_frame)
        wt_frame.grid(row=3, column=0, columnspan=6, sticky='w', pady=(4, 0))
        ttk.Label(wt_frame, text='τ weighting:').pack(side='left', padx=(0, 4))
        ttk.Radiobutton(wt_frame, text='Amplitude', variable=self._sv_tau_weighting,
                        value='amplitude', command=self._on_weighting_changed).pack(side='left')
        ttk.Radiobutton(wt_frame, text='Intensity', variable=self._sv_tau_weighting,
                        value='intensity', command=self._on_weighting_changed).pack(side='left')
        int_frame = ttk.Frame(ctrl_frame)
        int_frame.grid(row=4, column=0, columnspan=6, sticky='w', pady=(4, 0))
        ttk.Label(int_frame, text='Intensity:').pack(side='left', padx=(0, 4))
        ttk.Label(int_frame, text='Min').pack(side='left')
        self._sv_int_min = tk.StringVar()
        ttk.Entry(int_frame, textvariable=self._sv_int_min, width=7).pack(side='left', padx=2)
        ttk.Label(int_frame, text='Max').pack(side='left', padx=(6, 0))
        self._sv_int_max = tk.StringVar()
        ttk.Entry(int_frame, textvariable=self._sv_int_max, width=7).pack(side='left', padx=2)
        ttk.Button(int_frame, text='Auto', width=6,
                   command=self._auto_intensity_scale).pack(side='left', padx=2)
        self._sv_int_cmap = tk.StringVar(value='inferno')
        int_combo = ttk.Combobox(int_frame, textvariable=self._sv_int_cmap, state='readonly',
                                 width=9, values=display.INTENSITY_COLORMAPS)
        int_combo.pack(side='left', padx=(6, 2))
        int_combo.bind('<<ComboboxSelected>>', lambda _e: self._on_update_display())
        self._ptu_path = None
        self._lifetime_map = None
        self._pixel_maps = None
        self._intensity_map = None
        self._flim_cbar = None
        self._flim_color_scale = {
            'vmin': None,
            'vmax': None,
            'gamma': 1.0,
            'cmap': 'viridis',
        }
        self._int_display = {'vmin': None, 'vmax': None, 'cmap': 'inferno'}
        self._n_exp = 1
        self._irf_prompt = None
        self._fit_taus_ns = None
        self._roi_manager = RoiManager()
        self._roi_patches = {}
        self._drawing_mode = tk.StringVar(value='select')
        self._is_drawing = False
        self._draw_coords = []
        self._temp_line = None
        self._mouse_press_event = None
        self._roi_analysis_panel = None
        self._roi_drag = None
        self._setup_drawing_events()
        self._cached_decay_lines = []
        self._cached_decay_title = ''
        self._cached_decay_yscale = 'log'
        self._cached_resid_data = None
        self._setup_zoom()
    def load_fov(self, ptu_path: Optional[str], _keep_zstack=False):
        if not _keep_zstack:
            self._hide_zstack()
        self._lifetime_map = None
        self._intensity_map = None
        self._pixel_maps = None
        self._cached_resid_data = None
        if not ptu_path or not Path(ptu_path).exists():
            self._clear()
            self._status.set('Invalid PTU file')
            return
        try:
            self._ptu_path = ptu_path
            from flimkit.formats import FLIMFile
            import numpy as np
            ptu = FLIMFile(ptu_path, verbose=False)
            is_image = getattr(ptu, 'is_image', True)
            decay = ptu.summed_decay(channel=None)
            time_ns = ptu.time_ns
            self._ax_img.clear()
            if is_image:
                stack = ptu.pixel_stack(channel=None, binning=1)
                intensity = stack.sum(axis=2)
                self._intensity_map = intensity
                self._draw_intensity(self._ax_img, intensity)
            else:
                intensity = None
                self._ax_img.text(0.5, 0.5, 'Point measurement\nno image to reconstruct',
                                  ha='center', va='center', transform=self._ax_img.transAxes,
                                  fontsize=9, color='white')
            self._ax_img.set_title('Intensity', fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_img)
            self._ax_flim.clear()
            self._ax_flim.text(0.5, 0.5,
                               'Waiting for fit...' if is_image else 'No FLIM image\n(point measurement)',
                               ha='center', va='center',
                               transform=self._ax_flim.transAxes, fontsize=9, color='white')
            self._ax_flim.set_title('FLIM Lifetime', fontsize=10, fontweight='bold', color='white')
            self._ax_decay.clear()
            self._ax_decay.set_facecolor('white')
            self._ax_decay.semilogy(time_ns, decay, color='steelblue', linewidth=1.5)
            self._ax_decay.set_title('Summed Decay', fontsize=10, fontweight='bold', color='white')
            self._ax_decay.set_xlabel('Time (ns)', color='white')
            self._ax_decay.set_ylabel('Photon Count', color='white')
            self._ax_decay.grid(True, alpha=0.3)
            self._ax_decay.tick_params(labelsize=8, colors='white')
            self._ax_resid.clear()
            self._ax_resid.set_facecolor('white')
            self._ax_resid.tick_params(labelsize=7, colors='white')
            self._ax_resid.grid(True, alpha=0.3)
            self._cached_resid_data = None
            self._redraw_region_overlays()
            if is_image:
                self._sync_intensity_controls()
                self._ctrl_frame.grid()
            self._canvas_mpl.draw_idle()
            n_photons = int(decay.sum())
            if is_image:
                img_shape = intensity.shape
                self._status.set(f'✓ {Path(ptu_path).name} | {img_shape[0]}×{img_shape[1]}px | {n_photons} photons')
            else:
                self._status.set(f'✓ {Path(ptu_path).name} | point measurement, no image | {n_photons} photons')
        except Exception as e:
            self._clear()
            self._status.set(f'Error loading FOV: {str(e)[:50]}')
    def display_fit_results(self, ptu_path: str, fit_result: dict, _keep_zstack=False):
        if not _keep_zstack:
            self._hide_zstack()
        try:
            from flimkit.formats import FLIMFile
            import numpy as np
            global_summary = fit_result.get('global_summary', {})
            global_popt = fit_result.get('global_popt')
            _taus = global_summary.get('taus_ns')
            self._fit_taus_ns = ([float(x) for x in np.atleast_1d(_taus)]
                                 if _taus is not None and global_summary.get('fit_model') in (None, 'reconvolution') else None)
            irf_prompt = fit_result.get('irf_prompt')
            if irf_prompt is not None:
                self._irf_prompt = irf_prompt
            time_ns_from_result = fit_result.get('time_ns')
            decay_from_result = fit_result.get('decay')
            canvas = fit_result.get('canvas')
            if decay_from_result is not None and time_ns_from_result is not None:
                decay = decay_from_result
                time_ns = time_ns_from_result
            else:
                if ptu_path and Path(ptu_path).exists():
                    ptu = FLIMFile(ptu_path, verbose=False)
                    decay = ptu.summed_decay(channel=None)
                    time_ns = ptu.time_ns
                else:
                    decay = None
                    time_ns = None
            intensity = None
            if canvas is not None and 'intensity' in canvas:
                intensity = canvas['intensity']
            elif 'intensity' in fit_result:
                intensity = fit_result['intensity']
            elif ptu_path and Path(ptu_path).exists():
                ptu = FLIMFile(ptu_path, verbose=False)
                if getattr(ptu, 'is_image', True):
                    stack = ptu.pixel_stack(channel=None, binning=1)
                    intensity = stack.sum(axis=2)
            if intensity is None:
                intensity = np.ones((512, 512), dtype=np.float32)
            from flimkit.utils.display import compute_weighted_lifetime
            pixel_maps = fit_result.get('pixel_maps')
            if pixel_maps is None and canvas is not None:
                pixel_maps = {k: v for k, v in canvas.items()
                             if k not in ('intensity', 'coverage')}
            nexp = global_summary.get('n_exp', len(global_summary.get('taus_ns', [])))
            if nexp == 0:
                nexp = sum(1 for k in range(1, 4) if f'tau{k}_mean_ns' in global_summary)
            lifetime_map = None
            if pixel_maps and nexp > 0:
                try:
                    lifetime_map = compute_weighted_lifetime(
                        pixel_maps, intensity, n_exp=nexp,
                        weighting=self._sv_tau_weighting.get(),
                    )
                except Exception as e:
                    print(f'  - Warning: Could not compute lifetime map: {e}')
                    lifetime_map = None
            if (lifetime_map is not None and intensity is not None
                    and lifetime_map.shape != intensity.shape[:2]):
                try:
                    import cv2 as _cv2
                    th, tw = intensity.shape[:2]
                    lifetime_map = _cv2.resize(
                        lifetime_map.astype(np.float32), (tw, th),
                        interpolation=_cv2.INTER_NEAREST)
                except Exception as _upe:
                    print(f'  - Could not upsample lifetime_map: {_upe}')
            self._lifetime_map = lifetime_map
            self._pixel_maps = pixel_maps
            self._intensity_map = intensity
            self._n_exp = nexp
            if 'intensity' not in fit_result and intensity is not None:
                fit_result['intensity'] = intensity
            if lifetime_map is not None:
                fit_result['lifetime'] = lifetime_map
            if pixel_maps:
                fit_result['pixel_maps'] = pixel_maps
            taus_fit = global_summary.get('taus_ns', [])
            model = global_summary.get('model')
            self._ax_img.clear()
            self._draw_intensity(self._ax_img, intensity)
            self._ax_img.set_title('Intensity', fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_img)
            self._ax_flim.clear()
            if self._lifetime_map is not None and np.any(~np.isnan(self._lifetime_map)):
                scaled = display.apply_color_scale(
                    self._lifetime_map,
                    vmin=self._flim_color_scale['vmin'],
                    vmax=self._flim_color_scale['vmax'],
                    gamma=self._flim_color_scale['gamma'],
                )
                cmap = display.get_colormap(self._flim_color_scale['cmap'])
                cmap.set_bad(color='black')
                im = self._ax_flim.imshow(scaled, cmap=cmap, origin='upper', vmin=0, vmax=1)
                self._ax_flim.set_title('FLIM Lifetime (ns)', fontsize=9, fontweight='bold', color='white')
                self._strip_image_axes(self._ax_flim)
                valid_data = self._lifetime_map[~np.isnan(self._lifetime_map)]
                if valid_data.size > 0:
                    from flimkit.utils.export_png import lifetime_limits, colorbar_ticks
                    cs = self._flim_color_scale
                    data_min, data_max = lifetime_limits(self._lifetime_map, cs['vmin'], cs['vmax'])
                    self._ax_cbar.clear()
                    cbar = self._fig.colorbar(im, cax=self._ax_cbar)
                    cbar.set_label('τ (ns)', fontsize=8, color='white')
                    self._flim_cbar = cbar
                    tick_positions, tick_values = colorbar_ticks(data_min, data_max, cs.get('gamma') or 1.0)
                    cbar.set_ticks(tick_positions)
                    cbar.set_ticklabels([f'{v:.2f}' for v in tick_values], fontsize=7, color='white')
                    cbar.ax.tick_params(colors='white')
                else:
                    self._ax_cbar.clear()
            else:
                self._ax_flim.text(0.5, 0.6, 'No FLIM data', ha='center', va='center',
                                  transform=self._ax_flim.transAxes, fontsize=9, color='white')
                self._ax_flim.text(0.5, 0.35, '(enable per-pixel fitting)', ha='center', va='center',
                                  transform=self._ax_flim.transAxes, fontsize=8, color='white', style='italic')
                self._ax_flim.set_title('FLIM Lifetime', fontsize=10, fontweight='bold', color='white')
            self._redraw_region_overlays()
            self._ax_decay.clear()
            self._ax_decay.set_facecolor('white')
            if decay is None or len(decay) == 0:
                self._ax_decay.text(0.5, 0.5, 'No decay data', ha='center', va='center',
                                  transform=self._ax_decay.transAxes)
            else:
                self._ax_decay.semilogy(time_ns, decay, 'o-', color='steelblue',
                                        linewidth=1.5, markersize=3, label='Measured', alpha=0.7)
                if irf_prompt is not None and len(irf_prompt) > 0:
                    irf_max = irf_prompt.max()
                    if irf_max > 0:
                        irf_scaled = (irf_prompt / irf_max) * decay.max() * 0.2
                        irf_time = time_ns[:len(irf_prompt)]
                        self._ax_decay.semilogy(irf_time, np.maximum(irf_scaled, 1e-2),
                                              linewidth=2.0, color='orange', label='IRF', alpha=0.8)
                model = display.summary_model(global_summary, fit_result)
                if model is not None and len(model) > 0:
                    global_summary = dict(global_summary, model=model)
                    self._ax_decay.semilogy(time_ns[:len(model)], model[:len(time_ns)], linewidth=2.0,
                                          color='red', label='Fitted', alpha=0.8)
            self._ax_decay.set_title(f"Summed Decay{f' ({nexp}-exp fit)' if nexp > 0 else ''}",
                                    fontsize=10, fontweight='bold', color='white')
            self._ax_decay.set_xlabel('Time (ns)', color='white')
            self._ax_decay.set_ylabel('Photon Count', color='white')
            if decay is not None and len(decay) > 0:
                self._ax_decay.legend(fontsize=8, loc='upper right', labelcolor='black')
            self._ax_decay.grid(True, alpha=0.3)
            self._ax_decay.tick_params(labelsize=8, colors='white')
            self.draw_residuals(time_ns, decay, global_summary)
            self._ctrl_frame.grid()
            self._canvas_mpl.draw_idle()
            status = f'✓ Fit complete'
            chi2_tail = global_summary.get('reduced_chi2_tail')
            if chi2_tail is not None:
                status += f' | χ²_r(tail)={chi2_tail:.3f}'
            if nexp > 0:
                taus = [global_summary.get(f'taus_ns', [])[i] if i < len(global_summary.get('taus_ns', [])) else None
                        for i in range(nexp)]
                taus_str = ', '.join([f'{t:.3f}' for t in taus if t is not None])
                status += f' | τ=[{taus_str}] ns'
            self._status.set(status)
            print(f'  - Status: {status}')
        except Exception as e:
            import traceback
            print(f'[FOV Preview] Error displaying fit results:')
            traceback.print_exc()
            self._status.set(f'Error: {str(e)[:60]}')
            self._status.set(f'Error displaying fit: {str(e)[:50]}')
    def display_zstack(self, slices, ptu_path=None):
        self._zstack = list(slices) if slices else None
        if not self._zstack:
            self._hide_zstack()
            return
        n = len(self._zstack)
        self._z_slider.configure(to=max(n - 1, 0))
        self._zbar.grid()
        self._z_i = 0
        self._sync_z_slider()
        self._show_zstack_slice(0)

    def _hide_zstack(self):
        self._zstack = None
        self._series = None
        try:
            self._zbar.grid_remove()
        except Exception:
            pass

    def display_series(self, planes, output_dir):
        self._zstack = None
        self._series = [dict(p, _root=str(output_dir)) for p in planes] if planes else None
        if not self._series:
            self._hide_zstack()
            return
        self._z_slider.configure(to=max(len(self._series) - 1, 0))
        self._zbar.grid()
        self._z_i = 0
        self._sync_z_slider()
        self._show_series_plane(0)

    def _series_plane_label(self, desc, i):
        parts = []
        if desc.get('t') is not None:
            parts.append(f"t{desc['t']}")
        if desc.get('z') is not None:
            parts.append(f"z{desc['z']}")
        head = ' '.join(parts) or desc.get('name', '')
        return f'{head}  ({i + 1}/{len(self._series)})'

    def _show_series_plane(self, i):
        desc = self._series[i]
        self._z_label.set(self._series_plane_label(desc, i))
        plane_dir = Path(desc['_root']) / desc.get('dir', desc.get('name', ''))
        keep = self._series
        self.load_stitched_roi(str(plane_dir))
        self._series = keep
        self._zbar.grid()

    def _sync_z_slider(self):
        self._z_slider_updating = True
        try:
            self._z_slider.set(self._z_i)
        finally:
            self._z_slider_updating = False

    def _on_z_slider(self, value):
        if self._z_slider_updating:
            return
        stack = self._series or self._zstack
        if not stack:
            return
        i = max(0, min(int(round(float(value))), len(stack) - 1))
        if i == self._z_i:
            return
        self._z_i = i
        if self._series:
            self._show_series_plane(i)
        else:
            self._show_zstack_slice(i)

    def _show_zstack_slice(self, i):
        desc = self._zstack[i]
        self._z_label.set(f"z {desc.get('z', i + 1)}  ({i + 1}/{len(self._zstack)})")
        fit_result = desc.get('fit_result')
        if fit_result is not None:
            self.display_fit_results(desc.get('ptu_path'), fit_result, _keep_zstack=True)
        else:
            self.load_fov(desc.get('ptu_path'), _keep_zstack=True)
        if self._display_mode != 'flim' or not self._decay_visible:
            self._rebuild_layout()

    def load_stitched_roi(self, output_dir: str):
        if not output_dir:
            self._clear()
            self._status.set('No output directory')
            return
        try:
            from pathlib import Path
            import numpy as np
            import tifffile
            out_path = Path(output_dir)
            intensity_files = sorted(out_path.glob('*_stitched_intensity.tif'))
            if not intensity_files:
                intensity_files = sorted(out_path.glob('*_intensity.tif'))
            if not intensity_files:
                self._clear()
                self._status.set('No stitched image found')
                return
            intensity = tifffile.imread(str(intensity_files[0]))
            self._intensity_map = intensity
            self._ax_img.clear()
            self._draw_intensity(self._ax_img, intensity)
            self._ax_img.set_title('Stitched ROI', fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_img)
            lifetime_data = None
            lifetime_min, lifetime_max = None, None
            lifetime_full = sorted(out_path.glob('*_tau_intensity_weighted_fullrange.tif'))
            if lifetime_full:
                try:
                    lifetime_data = tifffile.imread(str(lifetime_full[0])).astype(np.float32)
                    valid = np.isfinite(lifetime_data)
                    if valid.any():
                        lifetime_min = float(np.nanmin(lifetime_data[valid]))
                        lifetime_max = float(np.nanpercentile(lifetime_data[valid], 98))
                        print(f'  ✓ Loaded full-range lifetime: {lifetime_min:.2f}-{lifetime_max:.2f} ns')
                except Exception as e:
                    print(f'  - Could not load full-range lifetime: {e}')
            if lifetime_data is None:
                lifetime_disp = sorted(out_path.glob('*_tau_intensity_weighted.tif'))
                if lifetime_disp:
                    try:
                        lifetime_data = tifffile.imread(str(lifetime_disp[0])).astype(np.float32)
                        lifetime_data = lifetime_data / 65535.0 * 5.0
                        lifetime_min, lifetime_max = 0.0, 5.0
                        print(f'  ✓ Loaded display-scaled lifetime: 0-5 ns')
                    except Exception as e:
                        print(f'  - Could not load display-scaled lifetime: {e}')
            if lifetime_data is not None:
                self._ax_flim.clear()
                if lifetime_min is None or lifetime_max is None or lifetime_max <= lifetime_min:
                    lifetime_min = 0.0
                    lifetime_max = 5.0
                    if lifetime_max <= lifetime_min:
                        lifetime_max = lifetime_min + 0.1
                lifetime_norm = np.clip((lifetime_data - lifetime_min) / (lifetime_max - lifetime_min), 0, 1)
                im = self._ax_flim.imshow(lifetime_norm, cmap='viridis', origin='upper', vmin=0, vmax=1)
                self._ax_flim.set_title(f'FLIM Lifetime ({lifetime_min:.2f}-{lifetime_max:.2f} ns)',
                                       fontsize=9, fontweight='bold', color='white')
                self._strip_image_axes(self._ax_flim)
                self._ax_cbar.clear()
                cbar = self._fig.colorbar(im, cax=self._ax_cbar, label='τ (ns)')
                _min, _max = lifetime_min, lifetime_max
                def _fmt_ns(x, pos):
                    return f'{_min + x * (_max - _min):.1f}'
                from matplotlib.ticker import FuncFormatter
                cbar.ax.yaxis.set_major_formatter(FuncFormatter(_fmt_ns))
                cbar.ax.tick_params(labelsize=7)
            else:
                self._ax_flim.clear()
                self._ax_flim.text(0.5, 0.5, 'Lifetime map not available', ha='center', va='center',
                                  transform=self._ax_flim.transAxes, fontsize=9, color='white')
                self._ax_flim.set_title('FLIM Lifetime', fontsize=10, fontweight='bold', color='white')
            self._ax_decay.clear()
            self._ax_decay.set_facecolor('white')
            self._ax_decay.text(0.5, 0.5, 'Per-tile fit complete ✓',
                               ha='center', va='center', transform=self._ax_decay.transAxes,
                               fontsize=10, color='forestgreen', fontweight='bold')
            self._canvas_mpl.draw_idle()
            img_shape = intensity.shape
            self._status.set(f'✓ Tile fit | {img_shape[0]}×{img_shape[1]}px')
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._clear()
            self._status.set(f'Error loading stitched: {str(e)[:50]}')
    def _clear(self):
        self._ax_img.clear()
        self._ax_flim.clear()
        self._ax_decay.clear()
        self._ax_decay.set_facecolor('white')
        self._ax_cbar.clear()
        self._flim_cbar = None
        self._ax_img.set_title('No FOV loaded', color='white')
        self._ax_flim.set_title('FLIM Lifetime', color='white')
        self._ax_decay.text(0.5, 0.5, 'Load a PTU file →',
                           ha='center', va='center', transform=self._ax_decay.transAxes,
                           fontsize=10, color='#888')
        self._ctrl_frame.grid_remove()
        self._canvas_mpl.draw_idle()
    def _on_weighting_changed(self):
        import numpy as np
        if self._pixel_maps is None or self._intensity_map is None:
            return
        from flimkit.utils.display import compute_weighted_lifetime
        try:
            lifetime_map = compute_weighted_lifetime(
                self._pixel_maps, self._intensity_map, n_exp=self._n_exp,
                weighting=self._sv_tau_weighting.get(),
            )
        except Exception as e:
            print(f'  - Could not recompute lifetime map: {e}')
            return
        if (lifetime_map is not None
                and lifetime_map.shape != self._intensity_map.shape[:2]):
            try:
                import cv2 as _cv2
                th, tw = self._intensity_map.shape[:2]
                lifetime_map = _cv2.resize(lifetime_map.astype(np.float32), (tw, th),
                                           interpolation=_cv2.INTER_NEAREST)
            except Exception:
                pass
        self._lifetime_map = lifetime_map
        self._update_flim_display()
    def draw_residuals(self, time_ns, decay, global_summary):
        import numpy as np
        ax = self._ax_resid
        ax.clear()
        ax.set_facecolor('white')
        global_summary = global_summary or {}
        resid = display.compute_residuals(decay, global_summary.get('model'),
                                          global_summary.get('residuals'))
        if resid is not None and time_ns is not None:
            t = np.asarray(time_ns)[:len(resid)]
            resid = resid[:len(t)]
            self._cached_resid_data = (t.copy(), resid)
            ax.plot(t, resid, color='steelblue', linewidth=1.0)
            ax.axhline(0, color='red', linewidth=1.0, linestyle='--', alpha=0.8)
            ax.set_ylabel('Resid. (σ)', fontsize=7, color='white')
            chi2_r = global_summary.get('reduced_chi2_tail')
            if chi2_r is not None:
                ax.annotate(
                    f'χ²_r = {float(chi2_r):.3f}',
                    xy=(0.98, 0.85), xycoords='axes fraction',
                    ha='right', va='top', fontsize=7,
                    color='white',
                    bbox=dict(boxstyle='round,pad=0.2', fc='#333333', alpha=0.7),
                )
        else:
            self._cached_resid_data = None
        ax.set_xlabel('Time (ns)', color='white')
        ax.tick_params(labelsize=7, colors='white')
        ax.grid(True, alpha=0.3)

    def _intensity_limits(self, intensity):
        import numpy as np
        lo = self._int_display.get('vmin')
        hi = self._int_display.get('vmax')
        if lo is None:
            lo = 0.0
        if hi is None:
            finite = np.asarray(intensity)[np.isfinite(intensity)]
            hi = float(np.percentile(finite, 99)) if finite.size > 0 else 1.0
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def _draw_intensity(self, ax, intensity):
        lo, hi = self._intensity_limits(intensity)
        cmap = display.get_colormap(self._int_display.get('cmap', 'inferno'))
        return ax.imshow(intensity, cmap=cmap, origin='upper', vmin=lo, vmax=hi)

    def _read_intensity_controls(self):
        def num(var):
            text = var.get().strip()
            if text == '':
                return None
            try:
                return float(text)
            except ValueError:
                return None
        self._int_display = {
            'vmin': num(self._sv_int_min),
            'vmax': num(self._sv_int_max),
            'cmap': self._sv_int_cmap.get() or 'inferno',
        }

    def _sync_intensity_controls(self):
        cs = self._int_display
        self._sv_int_min.set('' if cs.get('vmin') is None else f"{cs['vmin']:g}")
        self._sv_int_max.set('' if cs.get('vmax') is None else f"{cs['vmax']:g}")
        self._sv_int_cmap.set(cs.get('cmap', 'inferno'))

    def _sync_flim_controls(self):
        cs = self._flim_color_scale
        self._sv_tau_min.set('' if cs.get('vmin') is None else f"{cs['vmin']:.2f}")
        self._sv_tau_max.set('' if cs.get('vmax') is None else f"{cs['vmax']:.2f}")
        self._sv_gamma.set(str(cs.get('gamma', 1.0)))
        self._sv_cmap.set(cs.get('cmap', 'viridis'))

    def _update_intensity_display(self):
        if self._intensity_map is None or not self._ax_img.get_visible():
            return
        title = self._ax_img.get_title() or 'Intensity'
        self._ax_img.clear()
        self._draw_intensity(self._ax_img, self._intensity_map)
        self._ax_img.set_title(title, fontsize=9, fontweight='bold', color='white')
        self._strip_image_axes(self._ax_img)
        self._redraw_region_overlays()
        self._canvas_mpl.draw_idle()

    def _auto_intensity_scale(self):
        self._sv_int_min.set('')
        self._sv_int_max.set('')
        self._on_update_display()

    def _on_update_display(self):
        self._read_intensity_controls()
        self._update_intensity_display()
        self._update_flim_display()
        if self._lifetime_map is None:
            self._save_color_scale_update()

    def _auto_detect_scale(self):
        import numpy as np
        if self._lifetime_map is None:
            return
        valid_data = self._lifetime_map[~np.isnan(self._lifetime_map)]
        if valid_data.size > 0:
            vmin = np.percentile(valid_data, 2)
            vmax = np.percentile(valid_data, 98)
            self._sv_tau_min.set(f'{vmin:.2f}')
            self._sv_tau_max.set(f'{vmax:.2f}')
            self._update_flim_display()
    def _update_flim_display(self):
        import numpy as np
        if self._lifetime_map is None or not np.any(~np.isnan(self._lifetime_map)):
            return
        try:
            try:
                vmin = float(self._sv_tau_min.get()) if self._sv_tau_min.get() else None
            except ValueError:
                vmin = None
            try:
                vmax = float(self._sv_tau_max.get()) if self._sv_tau_max.get() else None
            except ValueError:
                vmax = None
            try:
                gamma = float(self._sv_gamma.get())
                if gamma <= 0:
                    gamma = 1.0
            except ValueError:
                gamma = 1.0
            cmap_name = self._sv_cmap.get()
            self._flim_color_scale['vmin'] = vmin
            self._flim_color_scale['vmax'] = vmax
            self._flim_color_scale['gamma'] = gamma
            self._flim_color_scale['cmap'] = cmap_name
            self._save_color_scale_update()
            scaled = display.apply_color_scale(
                self._lifetime_map, vmin=vmin, vmax=vmax, gamma=gamma
            )
            self._ax_flim.clear()
            self._ax_cbar.clear()
            self._flim_cbar = None
            cmap = display.get_colormap(cmap_name)
            cmap.set_bad(color='black')
            im = self._ax_flim.imshow(scaled, cmap=cmap, origin='upper', vmin=0, vmax=1)
            self._ax_flim.set_title('FLIM Lifetime (ns)', fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_flim)
            valid_data = self._lifetime_map[~np.isnan(self._lifetime_map)]
            if valid_data.size > 0:
                from flimkit.utils.export_png import lifetime_limits, colorbar_ticks
                data_min, data_max = lifetime_limits(self._lifetime_map, vmin, vmax)
                self._ax_cbar.clear()
                cbar = self._fig.colorbar(im, cax=self._ax_cbar)
                cbar.set_label('τ (ns)', fontsize=8, color='white')
                self._flim_cbar = cbar
                tick_positions, tick_values = colorbar_ticks(data_min, data_max, gamma)
                cbar.set_ticks(tick_positions)
                cbar.set_ticklabels([f'{v:.2f}' for v in tick_values], fontsize=7, color='white')
                cbar.ax.tick_params(colors='white')
            else:
                self._ax_cbar.clear()
            self._redraw_region_overlays()
            self._canvas_mpl.draw_idle()
        except Exception as e:
            print(f'Error updating FLIM display: {e}')
    def _save_color_scale_update(self):
        try:
            if not self._ptu_path:
                return
            from pathlib import Path
            import json
            import numpy as np
            ptu_path = Path(self._ptu_path)
            session_file = ptu_path.parent / f'{ptu_path.stem}.roi_session.npz'
            if not session_file.exists():
                return
            from flimkit.utils.session import load_session_npz
            session_data = {k: v.item() if v.ndim == 0 else v for k, v in load_session_npz(session_file).items()}
            session_data['fov_color_scale'] = json.dumps(self._flim_color_scale)
            session_data['fov_intensity_scale'] = json.dumps(self._int_display)
            np.savez_compressed(session_file, **session_data)
            print(f'[Color Scale] ✓ Saved to {session_file.name}')
        except Exception as e:
            print(f'[Color Scale] Could not save update: {e}')
    def _save_regions_update(self):
        try:
            if not self._ptu_path:
                return
            from pathlib import Path
            import json
            import numpy as np
            from datetime import datetime
            ptu_path = Path(self._ptu_path)
            session_file = ptu_path.parent / f'{ptu_path.stem}.roi_session.npz'
            if session_file.exists():
                from flimkit.utils.session import load_session_npz
                session_data = {k: v.item() if v.ndim == 0 else v for k, v in load_session_npz(session_file).items()}
            else:
                session_data = {
                    'timestamp': datetime.now().isoformat(),
                    'source': str(self._ptu_path),
                    'form_state_json': json.dumps({}, default=str),
                }
                if self._lifetime_map is not None:
                    session_data['fov_lifetime_map'] = self._lifetime_map
                if self._intensity_map is not None:
                    session_data['fov_intensity_map'] = self._intensity_map
                session_data['fov_color_scale'] = json.dumps(self._flim_color_scale)
                session_data['fov_intensity_scale'] = json.dumps(self._int_display)
                session_data['fov_n_exp'] = self._n_exp
                if self._ptu_path:
                    session_data['fov_ptu_path'] = self._ptu_path
            session_data['fov_regions'] = self._roi_manager.to_json()
            np.savez_compressed(session_file, **session_data)
            print(f'[ROI Manager] ✓ Saved {len(self._roi_manager.regions)} region(s) to {session_file.name}')
        except Exception as e:
            print(f'[ROI Manager] Could not save regions: {e}')
    def _load_regions_from_json(self, json_str: str):
        try:
            self._roi_manager = RoiManager.from_json(json_str)
            print(f'[ROI Manager] ✓ Loaded {len(self._roi_manager.regions)} region(s)')
            self._redraw_region_overlays()
        except Exception as e:
            print(f'[ROI Manager] Could not load regions: {e}')
    def _redraw_region_overlays(self):
        import matplotlib.patches as mpatches
        from flimkit.utils.roi import get_rectangle_patch, get_ellipse_patch, get_polygon_patch
        target_axes = [ax for ax in (self._ax_flim, self._ax_img) if ax.get_visible()]
        for patches in self._roi_patches.values():
            for patch in (patches if isinstance(patches, list) else [patches]):
                try:
                    patch.remove()
                except (ValueError, NotImplementedError):
                    pass
        self._roi_patches = {}
        for region in self._roi_manager.get_all_regions():
            region_id = region['id']
            tool_type = region['tool']
            coords = region['coords']
            color = self._roi_manager.get_color(region_id)
            linewidth = 2.5 if region_id == self._roi_manager.get_selected_id() else 1.5
            patches_for_region = []
            for ax in target_axes:
                try:
                    if tool_type == 'rect':
                        patch = get_rectangle_patch(coords, edgecolor=color, linewidth=linewidth)
                    elif tool_type == 'ellipse':
                        patch = get_ellipse_patch(coords, edgecolor=color, linewidth=linewidth)
                    elif tool_type in ('polygon', 'freehand'):
                        patch = get_polygon_patch(coords, edgecolor=color, linewidth=linewidth)
                    else:
                        continue
                    ax.add_patch(patch)
                    patches_for_region.append(patch)
                except Exception as e:
                    print(f'[ROI] Could not draw region {region_id}: {e}')
            if patches_for_region:
                self._roi_patches[region_id] = patches_for_region
        self._canvas_mpl.draw_idle()
    @staticmethod
    def _strip_image_axes(ax):
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    def _setup_zoom(self):
        self._zoom_cid = self._canvas_mpl.mpl_connect('scroll_event', self._on_scroll_zoom)
        self._pan_press_cid = self._canvas_mpl.mpl_connect('button_press_event', self._on_pan_press)
        self._pan_release_cid = self._canvas_mpl.mpl_connect('button_release_event', self._on_pan_release)
        self._pan_motion_cid = self._canvas_mpl.mpl_connect('motion_notify_event', self._on_pan_motion)
        self._pan_origin = None
    def _on_scroll_zoom(self, event):
        ax = event.inaxes
        if ax is None or ax not in (self._ax_img, self._ax_flim):
            return
        if event.xdata is None or event.ydata is None:
            return
        base_scale = 1.3
        if event.button == 'up':
            scale_factor = 1 / base_scale
        elif event.button == 'down':
            scale_factor = base_scale
        else:
            return
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_range = (xlim[1] - xlim[0]) * scale_factor
        y_range = (ylim[1] - ylim[0]) * scale_factor
        ax.set_xlim([event.xdata - x_range * (event.xdata - xlim[0]) / (xlim[1] - xlim[0]),
                     event.xdata + x_range * (xlim[1] - event.xdata) / (xlim[1] - xlim[0])])
        ax.set_ylim([event.ydata - y_range * (event.ydata - ylim[0]) / (ylim[1] - ylim[0]),
                     event.ydata + y_range * (ylim[1] - event.ydata) / (ylim[1] - ylim[0])])
        self._canvas_mpl.draw_idle()
    def _on_pan_press(self, event):
        if event.button == 1 and self._drawing_mode.get() != 'select':
            return
        ax = event.inaxes
        if ax is None or ax not in self._active_image_axes():
            return
        if event.xdata is None:
            return
        if event.button == 3:
            selected_id = self._roi_manager.get_selected_id()
            if selected_id is None:
                selected_id = self._hit_test_roi(event.xdata, event.ydata, ax)
            if selected_id is not None:
                self._start_roi_drag(selected_id, event.xdata, event.ydata)
                return
        self._pan_origin = (event.xdata, event.ydata, ax)
    def _on_pan_release(self, event):
        if self._roi_drag is not None:
            self._finish_roi_drag()
        self._pan_origin = None
    def _on_pan_motion(self, event):
        if self._roi_drag is not None:
            if event.xdata is not None and event.ydata is not None:
                self._update_roi_drag(event.xdata, event.ydata)
            return
        if self._pan_origin is None:
            return
        ox, oy, ax = self._pan_origin
        if event.inaxes != ax or event.xdata is None:
            return
        dx = ox - event.xdata
        dy = oy - event.ydata
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
        ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
        self._canvas_mpl.draw_idle()
    def _hit_test_roi(self, x, y, ax):
        for region_id, patches in self._roi_patches.items():
            for patch in (patches if isinstance(patches, list) else [patches]):
                if patch.axes is ax and patch.contains_point(ax.transData.transform((x, y))):
                    return region_id
        return None
    def _start_roi_drag(self, region_id, x, y):
        self._roi_drag = {'id': region_id, 'ox': x, 'oy': y}
        self._roi_manager.select_region(region_id)
        self._redraw_region_overlays()
        if self._roi_analysis_panel:
            self._roi_analysis_panel._refresh_region_list()
    def _update_roi_drag(self, x, y):
        drag = self._roi_drag
        dx = x - drag['ox']
        dy = y - drag['oy']
        region = self._roi_manager.get_region(drag['id'])
        if region is None:
            self._roi_drag = None
            return
        new_coords = [[c[0] + dx, c[1] + dy] for c in region['coords']]
        self._roi_manager.update_region(drag['id'], coords=new_coords)
        drag['ox'] = x
        drag['oy'] = y
        self._redraw_region_overlays()
    def _finish_roi_drag(self):
        self._roi_drag = None
        self._save_regions_update()
        if self._roi_analysis_panel:
            self._roi_analysis_panel._refresh_region_list()
    def _on_display_mode_changed(self):
        new_mode = self._sv_display_mode.get()
        if new_mode == self._display_mode:
            return
        self._display_mode = new_mode
        self._rebuild_layout()
    def _toggle_decay(self):
        show = self._bv_show_decay.get()
        if show == self._decay_visible:
            return
        self._decay_visible = show
        self._rebuild_layout()
    def _rebuild_layout(self):
        from matplotlib.gridspec import GridSpec
        flim_title = self._ax_flim.get_title() if self._ax_flim.get_visible() else 'FLIM Lifetime (ns)'
        img_title = self._ax_img.get_title() if self._ax_img.get_visible() else 'Intensity'
        current_lines = []
        for line in self._ax_decay.get_lines():
            current_lines.append({
                'x': line.get_xdata().copy(),
                'y': line.get_ydata().copy(),
                'color': line.get_color(),
                'lw': line.get_linewidth(),
                'label': line.get_label(),
                'alpha': line.get_alpha(),
                'marker': line.get_marker(),
                'ms': line.get_markersize(),
            })
        if current_lines:
            self._cached_decay_lines = current_lines
            self._cached_decay_title = self._ax_decay.get_title()
            self._cached_decay_yscale = self._ax_decay.get_yscale()
        decay_lines = self._cached_decay_lines
        decay_title = self._cached_decay_title
        decay_yscale = self._cached_decay_yscale
        for ax in (self._ax_img, self._ax_flim, self._ax_cbar, self._ax_decay, self._ax_resid):
            ax.remove()
        if self._decay_visible:
            gs = GridSpec(3, 3, figure=self._fig,
                          height_ratios=[1, 0.6, 0.3],
                          width_ratios=[1, 1, 0.05],
                          hspace=0.38, wspace=0.15)
            self._ax_img = self._fig.add_subplot(gs[0, 0])
            self._ax_flim = self._fig.add_subplot(gs[0, 1])
            self._ax_cbar = self._fig.add_subplot(gs[0, 2])
            self._ax_decay = self._fig.add_subplot(gs[1, :])
            self._ax_resid = self._fig.add_subplot(gs[2, :], sharex=self._ax_decay)
        else:
            if self._display_mode == 'intensity':
                gs = GridSpec(1, 1, figure=self._fig)
                self._ax_img = self._fig.add_subplot(gs[0, 0])
                self._ax_flim = self._fig.add_axes([0, 0, 0.01, 0.01])
                self._ax_flim.set_visible(False)
                self._ax_cbar = self._fig.add_axes([0, 0, 0.01, 0.01])
                self._ax_cbar.set_visible(False)
            else:
                gs = GridSpec(1, 2, figure=self._fig,
                              width_ratios=[1, 0.05],
                              wspace=0.08)
                self._ax_flim = self._fig.add_subplot(gs[0, 0])
                self._ax_cbar = self._fig.add_subplot(gs[0, 1])
                self._ax_img = self._fig.add_axes([0, 0, 0.01, 0.01])
                self._ax_img.set_visible(False)
            self._ax_decay = self._fig.add_axes([0, 0, 0.01, 0.01])
            self._ax_decay.set_visible(False)
            self._ax_resid = self._fig.add_axes([0, 0, 0.01, 0.01])
            self._ax_resid.set_visible(False)
        for _ax in (self._ax_img, self._ax_flim):
            _ax.set_facecolor('black')
        if self._ax_img.get_visible() and self._intensity_map is not None:
            import numpy as np
            self._draw_intensity(self._ax_img, self._intensity_map)
            self._ax_img.set_title(img_title, fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_img)
        elif self._ax_img.get_visible():
            self._ax_img.set_title(img_title, fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_img)
        if self._ax_flim.get_visible():
            if self._lifetime_map is not None:
                import numpy as np
                scaled = display.apply_color_scale(
                    self._lifetime_map,
                    vmin=self._flim_color_scale['vmin'],
                    vmax=self._flim_color_scale['vmax'],
                    gamma=self._flim_color_scale['gamma'],
                )
                cmap = display.get_colormap(self._flim_color_scale['cmap'])
                cmap.set_bad(color='black')
                im = self._ax_flim.imshow(scaled, cmap=cmap, origin='upper',
                                           vmin=0, vmax=1)
                if self._ax_cbar.get_visible():
                    self._ax_cbar.clear()
                    self._flim_cbar = None
                    valid = self._lifetime_map[~np.isnan(self._lifetime_map)]
                    if valid.size > 0:
                        from flimkit.utils.export_png import lifetime_limits, colorbar_ticks
                        cs = self._flim_color_scale
                        d_min, d_max = lifetime_limits(self._lifetime_map, cs['vmin'], cs['vmax'])
                        cbar = self._fig.colorbar(im, cax=self._ax_cbar)
                        cbar.set_label('τ (ns)', fontsize=8, color='white')
                        self._flim_cbar = cbar
                        tp, tv = colorbar_ticks(d_min, d_max, cs.get('gamma') or 1.0)
                        cbar.set_ticks(tp)
                        cbar.set_ticklabels([f'{v:.2f}' for v in tv], fontsize=7, color='white')
                        cbar.ax.tick_params(colors='white')
            self._ax_flim.set_title(flim_title, fontsize=9, fontweight='bold', color='white')
            self._strip_image_axes(self._ax_flim)
        if self._decay_visible and decay_lines:
            for ld in decay_lines:
                self._ax_decay.plot(
                    ld['x'], ld['y'],
                    color=ld['color'], linewidth=ld['lw'],
                    label=ld['label'], alpha=ld['alpha'],
                    marker=ld['marker'], markersize=ld['ms'],
                )
            self._ax_decay.set_yscale(decay_yscale)
            self._ax_decay.set_title(decay_title, fontsize=10, fontweight='bold', color='white')
            self._ax_decay.set_xlabel('Time (ns)', color='white')
            self._ax_decay.set_ylabel('Photon Count', color='white')
            self._ax_decay.set_facecolor('white')
            self._ax_decay.tick_params(labelsize=8, colors='white')
            self._ax_decay.grid(True, alpha=0.3)
        if self._decay_visible and self._cached_resid_data is not None:
            t_r, res_r = self._cached_resid_data
            self._ax_resid.set_facecolor('white')
            self._ax_resid.plot(t_r, res_r, color='steelblue', linewidth=1.0)
            self._ax_resid.axhline(0, color='red', linewidth=1.0,
                                   linestyle='--', alpha=0.8)
            self._ax_resid.set_ylabel('Resid. (σ)', fontsize=7, color='white')
            self._ax_resid.set_xlabel('Time (ns)', color='white')
            self._ax_resid.tick_params(labelsize=7, colors='white')
            self._ax_resid.grid(True, alpha=0.3)
        self._redraw_region_overlays()
        self._setup_drawing_events()
        self._canvas_mpl.draw_idle()
    def _setup_drawing_events(self):
        for cid in getattr(self, '_draw_cids', []):
            self._canvas_mpl.mpl_disconnect(cid)
        self._draw_cids = [
            self._canvas_mpl.mpl_connect('button_press_event', self._on_draw_press),
            self._canvas_mpl.mpl_connect('motion_notify_event', self._on_draw_motion),
            self._canvas_mpl.mpl_connect('button_release_event', self._on_draw_release),
        ]
    def _active_image_axes(self):
        return {ax for ax in (self._ax_img, self._ax_flim) if ax.get_visible()}
    def _on_draw_press(self, event):
        if event.button != 1:
            return
        if not event.inaxes or event.inaxes not in self._active_image_axes():
            return
        mode = self._drawing_mode.get()
        if mode == 'select':
            return
        self._is_drawing = True
        self._draw_coords = [[event.xdata, event.ydata]]
        self._mouse_press_event = event
        print(f'[Drawing] Started {mode} at ({event.xdata:.1f}, {event.ydata:.1f})')
    def _on_draw_motion(self, event):
        if not self._is_drawing or not event.inaxes or event.inaxes not in self._active_image_axes():
            return
        mode = self._drawing_mode.get()
        if mode in ('rect', 'ellipse') and len(self._draw_coords) > 0:
            if self._temp_line is not None:
                try:
                    self._temp_line.remove()
                except Exception:
                    pass
                self._temp_line = None
            x0, y0 = self._draw_coords[0]
            x1, y1 = event.xdata, event.ydata
            from matplotlib.patches import Rectangle
            preview = Rectangle((min(x0, x1), min(y0, y1)),
                               abs(x1 - x0), abs(y1 - y0),
                               edgecolor='cyan', facecolor='none',
                               linewidth=1, linestyle='', alpha=0.5)
            event.inaxes.add_patch(preview)
            self._temp_line = preview
            self._canvas_mpl.draw_idle()
        elif mode in ('polygon', 'freehand'):
            self._draw_coords.append([event.xdata, event.ydata])
    def _on_draw_release(self, event):
        if not self._is_drawing or not event.inaxes or event.inaxes not in self._active_image_axes():
            return
        mode = self._drawing_mode.get()
        if mode in ('rect', 'ellipse'):
            if len(self._draw_coords) > 0:
                self._draw_coords.append([event.xdata, event.ydata])
                self._finalize_drawing(mode)
        elif mode == 'polygon':
            if len(self._draw_coords) >= 3 and event.button == 3:
                self._finalize_drawing(mode)
        elif mode == 'freehand':
            if len(self._draw_coords) >= 3:
                self._finalize_drawing(mode)
        if self._temp_line is not None:
            try:
                self._temp_line.remove()
            except Exception:
                pass
            self._temp_line = None
        self._is_drawing = False
    def _add_all_cells(self, seg_label, diameter=None):
        import inspect
        from tkinter import messagebox
        from flimkit.image.tools import cell_outlines
        from flimkit.plugins import segmenters
        if self._intensity_map is None:
            messagebox.showinfo('Segment Cells', 'Load an image first.')
            return 0
        seg = next((g for g in segmenters() if g.label == seg_label), None)
        if seg is None:
            messagebox.showerror('Segment Cells', 'No cell segmenter is loaded. Install cellpose, or add a segmenter plugin.')
            return 0
        kw = {'diameter': diameter} if diameter and 'diameter' in inspect.signature(seg.fn).parameters else {}
        print(f'[Cell] Running {seg.label} on the intensity image {kw}...')
        try:
            labels = np.asarray(seg.fn(np.asarray(self._intensity_map, dtype=np.float32), **kw))
        except Exception as e:
            messagebox.showerror('Segment Cells', f'{seg.label} failed: {type(e).__name__}: {e}')
            return 0
        if labels.shape != np.shape(self._intensity_map)[:2]:
            messagebox.showerror('Segment Cells', f'{seg.label} returned labels of shape {labels.shape}, expected {np.shape(self._intensity_map)[:2]}')
            return 0
        outlines = cell_outlines(labels.astype(np.int32))
        for coords in outlines:
            self._roi_manager.add_region(f'cell-{len(self._roi_manager.regions) + 1}', 'polygon', coords)
        self._redraw_region_overlays()
        self._save_regions_update()
        print(f'[Cell] Added {len(outlines)} cell region(s)')
        return len(outlines)
    def _finalize_drawing(self, tool_type: str):
        if len(self._draw_coords) < 2:
            print(f'[Drawing] Cancelled {tool_type} (insufficient points)')
            self._draw_coords = []
            return
        try:
            region_id = self._roi_manager.add_region(
                f'{tool_type}-{len(self._roi_manager.regions) + 1}',
                tool_type,
                self._draw_coords
            )
            self._redraw_region_overlays()
            self._save_regions_update()
            print(f'[Drawing] Added {tool_type} region {region_id}')
            if self._roi_analysis_panel:
                self._roi_analysis_panel._refresh_region_list()
        except Exception as e:
            print(f'[Drawing] Error finalizing: {e}')
        finally:
            self._draw_coords = []
    def grid(self, **kw):
        self.frame.grid(**kw)

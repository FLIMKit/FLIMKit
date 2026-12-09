from flimkit.plugins import tool, segmenter

FLIMKIT_PLUGIN_API = 1


@tool(id='irf_builder', label='Machine IRF Builder', menu='Tools', order=10)
def open_irf_builder(app):
    app._menu_irf_builder()


@tool(id='synth_generator', label='Generate Synthetic PTU...', menu='Tools', order=20)
def open_synth_generator(app):
    app._menu_synth_generator()


@tool(id='batch_tiled', label='Multi-Tile ROI Fit', menu='Tools/Batch Processing', order=110)
def open_batch_tiled(app):
    app._menu_batch_processing('tiled')


@tool(id='batch_fov', label='Single FOV Fit', menu='Tools/Batch Processing', order=120)
def open_batch_fov(app):
    app._menu_batch_processing('fov')


@tool(id='batch_timelapse', label='Timelapse Fit', menu='Tools/Batch Processing', order=130)
def open_batch_timelapse(app):
    app._menu_batch_processing('timelapse')


@segmenter(id='cellpose', label='Cellpose-SAM')
def cellpose_sam(intensity, diameter=None):
    from flimkit.image.tools import make_cell_mask
    return make_cell_mask(intensity, resize_to=None, return_labels=True, diameter=diameter)


@segmenter(id='intensity', label='Intensity threshold')
def intensity_threshold(intensity):
    import cv2
    smooth = cv2.GaussianBlur(intensity, (0, 0), 2)
    u8 = cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    _, mask = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.connectedComponents(mask)[1]

import numpy as np
from scipy.ndimage import morphology
from scipy.spatial.distance import directed_hausdorff

def calculate_hausdorff_distance(y_pred, y, percentile=None, directed=False, crop=True):
    def _is_tuple_rep(tup, dim):
        result = None
        if not isinstance(tup, tuple):
            result = (tup,) * dim
        elif len(tup) == dim:
            result = tuple(tup)

        if result is None:
            raise ValueError(f"Sequence must have length {dim}, but got {len(tup)}.")

        return result

    def _create_space_bounding_box(image, func=lambda x: x > 0, channel_indices=None, margin=0):
        data = image[[*_is_tuple_rep(channel_indices, len(image.shape[1:]))]] if channel_indices is not None else image
        data = np.any(func(data), axis=0)
        nonzero_idx = np.nonzero(data)
        margin = _is_tuple_rep(margin, data.ndim)

        box_start = [max(0, np.min(nonzero_idx[i]) - margin[i]) for i in range(data.ndim)]
        box_end = [min(data.shape[i], np.max(nonzero_idx[i]) + margin[i] + 1) for i in range(data.ndim)]

        return box_start, box_end

    def _calculate_percent_hausdorff_distance(y_pred_edges, y_edges):
        surface_distance = _get_surface_distance(y_pred_edges, y_edges)

        if surface_distance.shape == (0,):
            return np.inf

        if not percentile:
            return surface_distance.max()

        if 0 <= percentile <= 100:
            return np.percentile(surface_distance, percentile)

        raise ValueError(f"percentile should be a value between 0 and 100, get {percentile}.")

    def _get_surface_distance(y_pred_edges, y_edges):
        # 修改这里，使用了 logical_xor 函数
        surface_distance = np.logical_xor(y_pred_edges, y_edges)
        if not np.any(surface_distance):
            return np.array([])

        if not np.any(y_edges):
            dis = np.inf * np.ones_like(y_edges)
        else:
            dis = morphology.distance_transform_edt(~y_edges)

        surface_distance = dis[surface_distance]
        return surface_distance

    if y_pred.size == 0 or y_pred.shape != y.shape:
        raise ValueError("Labelfields should have the same shape.")

    y_pred_edges = morphology.binary_erosion(y_pred)
    y_edges = morphology.binary_erosion(y)

    if crop:
        if not np.any(y_pred_edges | y_edges):
            return np.zeros_like(y_pred), np.zeros_like(y)

        y_pred_edges, y_edges = np.expand_dims(y_pred_edges, 0), np.expand_dims(y_edges, 0)
        box_start, box_end = _create_space_bounding_box(y_pred_edges | y_edges)
        y_pred_edges, y_edges = np.squeeze(y_pred_edges[:, box_start[0]:box_end[0], box_start[1]:box_end[1]]), \
                               np.squeeze(y_edges[:, box_start[0]:box_end[0], box_start[1]:box_end[1]])

    return _calculate_percent_hausdorff_distance(y_pred_edges, y_edges)


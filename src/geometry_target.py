"""Garment geometry targets from the segmentation masks, for the auxiliary loss (docs/rgb_aug_progress.md §3, §7.8).

Why: the sock position (how far the sock is already pulled on) shows up in the head camera as a
vertical shift of the sock of about 24 px over 5-15 cm, 5-7 px between neighbouring positions. --rgb_aug
shifts whole images by -4..+12 px, so the absolute pixel position is no longer a reliable cue, and the
augmented models learned to ignore it (position gain 0.1-0.5, NONE 0.9). The geometry *relative* to the
grippers survives the warp, so the targets below are mostly gripper -> opening offsets, computed on the
masks after the same warp as the image.

Targets, in units of 10 % of the image (x / (W/10), y / (H/10); 1 unit = 32 px across, 24 px down):
  0 sock_x, 1 sock_y          sock centroid
  2 open_x, 3 open_y          opening: centroid of the sock-foot contact zone (where the foot enters)
  4 left_dx, 5 left_dy        opening - centroid of the image-left gripper
  6 right_dx, 7 right_dy      opening - centroid of the image-right gripper
`valid` marks which entries are defined (no sock, no contact zone or a gripper out of view -> False).
"""
import cv2
import numpy as np
import torch

GEOM_NAMES = ('sock_x', 'sock_y', 'open_x', 'open_y', 'left_dx', 'left_dy', 'right_dx', 'right_dy')
GEOM_DIM = len(GEOM_NAMES)
CONTACT_RADIUS = 6       # px; sock and foot closer than this touch (as mask_augment.protected_region)
MIN_AREA = 30            # px; smaller blobs are mask noise
MIN_BLOB = 10            # px; gripper parts (each gripper is usually 2 blobs, its fingers)
GRIPPER_GAP = 30         # px; a larger x gap between gripper parts separates the two grippers


def _dilate(mask, radius):
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) >= MIN_AREA else None


def gripper_centroids(gripper):
    """(image-left, image-right) gripper centroids; None for a side that is not visible.

    The gripper mask splits each gripper into parts (usually its two fingers), so blobs are grouped:
    sorted by x, cut at the widest x gap if it exceeds GRIPPER_GAP, each group's centroid weighted by
    area. Without such a gap only one gripper is taken to be visible, assigned by the side of the image
    centre it lies on."""
    count, _, stats, centers = cv2.connectedComponentsWithStats(gripper.astype(np.uint8), connectivity=8)
    blobs = sorted((centers[i][0], centers[i][1], stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)
                   if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB)
    if sum(b[2] for b in blobs) < MIN_AREA:
        return None, None
    blobs = np.array(blobs, dtype=np.float64)
    gaps = np.diff(blobs[:, 0])
    groups = [blobs]
    if len(gaps) and gaps.max() > GRIPPER_GAP:
        cut = int(gaps.argmax()) + 1
        groups = [blobs[:cut], blobs[cut:]]
    centroids = [tuple(np.average(g[:, :2], axis=0, weights=g[:, 2])) for g in groups
                 if g[:, 2].sum() >= MIN_AREA]
    if len(groups) == 2 and len(centroids) == 2:
        return centroids[0], centroids[1]
    if len(centroids) == 1:
        return (centroids[0], None) if centroids[0][0] < gripper.shape[1] / 2 else (None, centroids[0])
    return None, None


def geometry_target(sock, foot, gripper):
    """sock, foot, gripper: (H, W) bool arrays (or tensors). Returns (target float32 (8,), valid bool (8,))."""
    sock, foot, gripper = (np.asarray(m.numpy() if isinstance(m, torch.Tensor) else m, dtype=bool)
                           for m in (sock, foot, gripper))
    height, width = sock.shape
    scale = np.array([width / 10, height / 10], dtype=np.float32)
    target = np.zeros(GEOM_DIM, np.float32)
    valid = np.zeros(GEOM_DIM, bool)

    def put(index, point):
        if point is not None:
            target[index:index + 2] = np.asarray(point, np.float32) / scale
            valid[index:index + 2] = True

    put(0, _centroid(sock))
    opening = _centroid(_dilate(sock, CONTACT_RADIUS) & _dilate(foot, CONTACT_RADIUS)) if sock.any() and foot.any() else None
    put(2, opening)
    if opening is not None:
        for index, grip in zip((4, 6), gripper_centroids(gripper)):
            if grip is not None:
                put(index, np.subtract(opening, grip))
    return torch.from_numpy(target), torch.from_numpy(valid)

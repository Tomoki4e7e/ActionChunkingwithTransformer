"""Forward kinematics of the AIREC3 arms (URDF on this PC) and a camera matrix fitted to the gripper positions in the head image.
  python geometry.py fit      fit + validate -> out/camera.npz, out/camera_fit.txt
Positions are in the upper torso frame (torso_link_3; torso/head joints are not recorded). Gripper point = gripper base +
(0.181 + e, 0, -0.04) m (finger base midpoint pushed e along the fingers; e fitted, the masks show the fingers)."""
import csv, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = HERE / 'out'
URDF = Path('/home/airec/RL_tsukakoshi_ws/AIREC_description/urdf_output/airec3_gripper_v5.urdf')
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
ARM = {'L': slice(0, 7), 'R': slice(9, 16)}; WIDTH = {'L': 7, 'R': 16}
DIST = '--dist' in sys.argv     # pinhole + radial distortion instead of a plain 3 x 4 matrix (wide-angle lens)
J7_RPY = {'v5': None, 'v2': {'L': (1.5707963267948966, 0, 0), 'R': (-1.5707963267948966, 0, 0)}}    # the v2 file's joint_7 frame


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def T(xyz, rpy):
    m = np.eye(4); m[:3, :3] = rot(*rpy); m[:3, 3] = xyz; return m


def chain(side, variant='v5'):
    """[(fixed 4x4, axis or None)] from torso_link_3 to the gripper base."""
    root = ET.parse(URDF).getroot(); joints = {j.find('child').get('link'): j for j in root.findall('joint')}
    arm = 'left' if side == 'L' else 'right'; link, out = f'{arm}_gripper_gripper_base', []
    while link != 'torso_link_3':
        j = joints[link]; o = j.find('origin'); xyz = [float(v) for v in o.get('xyz').split()]; rpy = [float(v) for v in o.get('rpy').split()]
        if j.get('name') == f'{arm}_arm_joint_7' and J7_RPY[variant]: rpy = J7_RPY[variant][side]
        ax = j.find('axis'); out.append((T(xyz, rpy), np.array([float(v) for v in ax.get('xyz').split()]) if j.get('type') == 'revolute' else None, j.get('name')))
        link = j.find('parent').get('link')
    return out[::-1]


def axis_rot(axis, q):
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4); m[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K; return m


class FK:
    def __init__(self, variant='v5'):
        self.c = {s: chain(s, variant) for s in 'LR'}
        assert all(sum(a is not None for _, a, _ in c) == 7 for c in self.c.values())

    def base(self, side, q):
        """q (N, 7) -> (N, 4, 4) gripper base poses in torso_link_3."""
        out = []
        for qq in np.atleast_2d(q):
            m, k = np.eye(4), 0
            for F, a, _ in self.c[side]:
                m = m @ F
                if a is not None: m = m @ axis_rot(a, qq[k]); k += 1
            out.append(m)
        return np.stack(out)

    def point(self, side, q, e=0.):
        B = self.base(side, q); return B[:, :3, :3] @ np.array([0.181 + e, 0, -0.04]) + B[:, :3, 3]


def project(P, X):
    h = np.c_[X, np.ones(len(X))] @ P.T; return h[:, :2] / h[:, 2:3]


def dlt(X, x):
    mx, sx = x.mean(0), x.std(); mX, sX = X.mean(0), X.std()
    Tx = np.array([[1 / sx, 0, -mx[0] / sx], [0, 1 / sx, -mx[1] / sx], [0, 0, 1]]); TX = np.eye(4); TX[:3, :3] /= sX; TX[:3, 3] = -mX / sX
    xn = (np.c_[x, np.ones(len(x))] @ Tx.T)[:, :2]; Xn = np.c_[X, np.ones(len(X))] @ TX.T; A = []
    for (u, v), Xi in zip(xn, Xn):
        A.append(np.r_[Xi, 0, 0, 0, 0, -u * Xi]); A.append(np.r_[0, 0, 0, 0, Xi, -v * Xi])
    P = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4); P = np.linalg.inv(Tx) @ P @ TX
    from scipy.optimize import least_squares
    r = least_squares(lambda p: (project(p.reshape(3, 4), X) - x).ravel(), P.ravel() / np.linalg.norm(P), loss='soft_l1', f_scale=5.)
    return r.x.reshape(3, 4)


class Cam:
    """Pinhole camera with two radial distortion terms (the head camera is wide-angle): params fx, fy, cx, cy, k1, k2, rvec (3), t (3)."""
    def __init__(self, p): self.p = np.asarray(p, float)

    @property
    def R(self):
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(self.p[6:9]).as_matrix()

    @property
    def C(self): return -self.R.T @ self.p[9:12]

    def project(self, X):
        fx, fy, cx, cy, k1, k2 = self.p[:6]; Y = X @ self.R.T + self.p[9:12]; u, v = Y[:, 0] / Y[:, 2], Y[:, 1] / Y[:, 2]; r2 = u * u + v * v; f = 1 + k1 * r2 + k2 * r2 * r2
        return np.c_[fx * u * f + cx, fy * v * f + cy]


def fit_cam(P, X, x):
    """Start from the DLT matrix (its rotation and centre), refine with distortion."""
    from scipy.linalg import rq
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    K, R = rq(P[:, :3]); S = np.diag(np.sign(np.diag(K))); K, R = K @ S, S @ R
    if np.linalg.det(R) < 0: R = -R
    C = camera_centre(P); f = abs(K[1, 1] / K[2, 2]); p0 = np.r_[f, f, 160, 120, 0, 0, Rotation.from_matrix(R).as_rotvec(), -R @ C]
    r = least_squares(lambda p: (Cam(p).project(X) - x).ravel(), p0, loss='soft_l1', f_scale=5.)
    return Cam(r.x)


def camera_centre(P):
    return -np.linalg.solve(P[:, :3], P[:, 3])


def view_axes(P, X):
    """Unit depth axis (camera -> point) and image-plane axes (camera x right, y down, orthogonal to the ray) at points X (N, 3)."""
    from scipy.linalg import rq
    K, R = rq(P[:, :3]); S = np.diag(np.sign(np.diag(K))); K, R = K @ S, S @ R
    if np.linalg.det(R) < 0: R = -R
    C = camera_centre(P); d = X - C; d /= np.linalg.norm(d, axis=1, keepdims=True)
    ax = []
    for v in (R[0], R[1]):
        w = v[None] - (d @ v)[:, None] * d; ax.append(w / np.linalg.norm(w, axis=1, keepdims=True))
    return d, ax[0], ax[1], K, R, C


def centroid_frames(split, step):
    """(episode index, t, image-left centroid, image-right centroid, states) for frames where both grippers are seen."""
    sys.path.insert(0, str(ROOT / 'src'))
    from geometry_target import gripper_centroids
    d = DATA / split; st = np.load(d / 'robot_states.npy', mmap_mode='r'); g = np.load(d / 'camera_right_gripper.packbits.npy', mmap_mode='r')
    L = np.diff(np.load(d / 'episode_end.npy'), prepend=0); W = 320; rows = []
    for i in range(len(L)):
        for t in range(0, L[i], step):
            a, b = gripper_centroids(np.unpackbits(g[i, t], axis=-1, count=W).astype(bool))
            if a is not None and b is not None: rows.append((i, t, a, b, np.asarray(st[i, t, :18], np.float64)))
    return rows


def fit():
    OUT.mkdir(exist_ok=True); tr, te = centroid_frames('train', 15), centroid_frames('test', 15) + centroid_frames('eval', 15)
    print('frames with both grippers: train', len(tr), 'held-out', len(te)); best, lines = None, []
    for variant in ('v5', 'v2'):
        fk = FK(variant)
        for assign in (('imgleft=L',) if DIST else ('imgleft=L', 'imgleft=R')):
            for e in (0., .02, .04, .06, .08):
                def data(rows):
                    X, x = [], []
                    for _, _, a, b, s in rows:
                        pl, pr = fk.point('L', s[ARM['L']][None], e)[0], fk.point('R', s[ARM['R']][None], e)[0]
                        (A, B) = (pl, pr) if assign == 'imgleft=L' else (pr, pl)
                        X += [A, B]; x += [a, b]
                    return np.array(X), np.array(x)
                X, x = data(tr); P = dlt(X, x); Xt, xt = data(te)
                if DIST: P = fit_cam(P, X, x)
                pr = P.project if DIST else (lambda Z: project(P, Z))
                err, errt = np.linalg.norm(pr(X) - x, axis=1), np.linalg.norm(pr(Xt) - xt, axis=1)
                line = f'{variant} {assign} e={e:.2f}: train median {np.median(err):.1f} px, held-out median {np.median(errt):.1f} px, 90 % {np.percentile(errt, 90):.1f} px'
                print(line); lines.append(line)
                if best is None or np.median(errt) < best[0]: best = (np.median(errt), variant, assign, e, P, errt)
    med, variant, assign, e, P, errt = best
    if DIST:
        lines.append(f'BEST (distortion model) {variant} {assign} e={e}: held-out median {med:.1f} px, 90 % {np.percentile(errt, 90):.1f}; camera centre (torso_link_3) {np.round(P.C, 3)}; fx fy cx cy k1 k2 {np.round(P.p[:6], 2).tolist()}')
        np.savez(OUT / 'camera.npz', cam=P.p, variant=variant, assign=assign, e=e, held_out_err=errt)
    else:
        d, ux, uy, K, R, C = view_axes(P, FK(variant).point('L', np.zeros((1, 7)), e))
        lines.append(f'BEST (DLT) {variant} {assign} e={e}: held-out median {med:.1f} px; camera centre (torso_link_3) {np.round(C, 3)}; K {np.round(K / K[2, 2], 1).tolist()}')
    print(lines[-1]); (OUT / f'camera_fit{"_dist" if DIST else ""}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    {'fit': fit}[sys.argv[1]]()

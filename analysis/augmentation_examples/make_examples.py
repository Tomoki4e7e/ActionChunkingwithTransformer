"""Example strips of the visual augmentations used for model ④ (log/sock_v4/off_nogeom_noattn/20261222_0027_24).

Every panel is the output of the repository's own function (src/rgb_augment.py, src/mask_augment.py, src/scene_shift.py,
src/utils.py EpisodicDataset), with the ranges of ④'s saved config.yaml. For a single-transform strip the other transforms are set
to identity and the probability gates to 1. End points: the random draw inside the function is forced to its low / high end
(ranges collapsed, or the module's _uniform / torch.rand((3,1,1)) replaced); 'typical' is a plain seeded draw.
Images are at the resolution the model receives (320 x 240), not rescaled; a lower row, where present, is a 3x nearest zoom.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 python analysis/augmentation_examples/make_examples.py
"""
import json, os, sys
from dataclasses import replace
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2, numpy as np, torch, yaml
from PIL import Image, ImageDraw, ImageFont

ROOT, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
os.chdir(ROOT); sys.path.insert(0, 'src')
import mask_augment as M, rgb_augment as R, scene_shift as S, utils as U
from tactile_augment import TactileAugmentConfig
from tactile_empty_pattern import EmptyPattern
torch.set_num_threads(2); cv2.setNumThreads(1)

RUN = Path('log/sock_v4/off_nogeom_noattn/20261222_0027_24')
CONF = yaml.safe_load(open(RUN / 'config.yaml'))
DATA = CONF['dataset_dir']
tup = lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
RGB, MASK, OCC = R.RGBAugmentConfig(**tup(CONF['rgb_aug'])), M.MaskAugmentConfig(**tup(CONF['mask_aug'])), M.OcclusionAugmentConfig(**tup(CONF['occlusion_aug']))
SHIFT = S.SceneShift(S.SceneShiftConfig(**CONF['scene_shift']), DATA)
TAC = TactileAugmentConfig(**tup(CONF['tactile_aug']))
OFF = replace(RGB, p=1., shift_x=0., shift_up=0., shift_down=0., rotate_deg=0., scale=(1., 1.), brightness=0., contrast=0., saturation=0.,
              hue=0., gamma=(1., 1.), channel_gain=0., p_blur=0., p_noise=0., p_jpeg=0., p_shadow=0.)
MOFF = replace(MASK, p_garment=0., p_body=0., p_background=0.)

EP, T, EP2, T2 = 20, 45, 20, 90
names = [l.split(',')[1] for l in open(f'{DATA}/train/episodes.csv').read().split()[1:]]
frames = np.load(f'{DATA}/train/camera_right.npy', mmap_mode='r')
states = np.load(f'{DATA}/train/robot_states.npy', mmap_mode='r')
lengths = U.episode_lengths(f'{DATA}/train', states)
packed = {k: np.load(f'{DATA}/train/camera_right_{s}.packbits.npy', mmap_mode='r') for k, s in U.REGION_FILES.items()}
load = lambda e, t: (np.array(frames[e, t]), {k: M.unpack(p[e, t], 320) for k, p in packed.items()})
IMG, MASKS = load(EP, T)
tensor = lambda im: torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255
array = lambda x: (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()

# --- forced / logged draws -----------------------------------------------------------------------
drawn, forced, forced_gain = [], [], []
def uniform(low, high):
    f = forced.pop(0) if forced else None
    v = low + (high - low) * (torch.rand(()).item() if f is None else f)
    drawn.append(v); return v
R._uniform = M._uniform = uniform
class Torch:                     # rgb_augment's torch, with rand((3, 1, 1)) (channel gain) forced and logged
    def __getattr__(self, name): return getattr(torch, name)
    def rand(self, *a, **k):
        x = torch.rand(*a, **k)
        if a == (3, 1, 1):
            if forced_gain: x = torch.tensor(forced_gain.pop(0)).view(3, 1, 1)
            Torch.gain = x
        return x
R.torch = Torch()

def draw(fn, seed, force=(), gain=None):
    torch.manual_seed(seed); np.random.seed(seed)
    drawn.clear(); forced[:] = list(force); forced_gain[:] = [gain] if gain else []
    out = fn(tensor(IMG)); forced.clear(); forced_gain.clear()
    return array(out), list(drawn)

# --- strips --------------------------------------------------------------------------------------
FONT = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 16)
manifest = []
def strip(name, transform, panels, seeds, params, zoom=None, lines=False, source=None, note=''):
    """panels: [(label, image)]; zoom: (x, y) corner of the 106 x 64 region shown 3x below."""
    w, h, bar, gap, zh = 320, 240, 28, 6, 192
    H = bar + h + (gap + zh if zoom else 0)
    canvas = Image.new('RGB', (len(panels) * (w + gap) - gap, H), 'white'); d = ImageDraw.Draw(canvas)
    for i, (label, im) in enumerate(panels):
        x = i * (w + gap)
        while d.textlength(label, font=FONT) > w: raise ValueError(f'{name}: label too long: {label}')
        d.text((x + 2, 1), label, font=FONT, fill='black')
        canvas.paste(Image.fromarray(im), (x, bar))
        if zoom:
            zx, zy = zoom
            z = Image.fromarray(im[zy:zy + 64, zx:zx + 106]).resize((318, zh), Image.Resampling.NEAREST)
            canvas.paste(z, (x, bar + h + gap)); y0 = bar + h + gap
            d.rectangle((x + zx, bar + zy, x + zx + 105, bar + zy + 63), outline='yellow')
            if lines:            # fixed reference lines, same pixel position in every panel
                d.line((x + 159, y0, x + 159, y0 + zh), fill='cyan'); d.line((x, y0 + 96, x + 317, y0 + 96), fill='cyan')
    path = OUT / f'{name}.jpg'; canvas.save(path, quality=85)
    e, t = source or (EP, T)
    manifest.append(dict(file=path.name, kb=round(path.stat().st_size / 1024, 1), transform=transform, panels=[l for l, _ in panels],
                         parameters=params, seeds=seeds, split='train', episode_index=e, episode=names[e], frame=t,
                         raw_frame=int(open(f'{DATA}/train/episodes.csv').read().split()[1 + e].split(',')[2]) + t,
                         native_resolution='320x240 (panels not rescaled)', zoom_3x_region_xywh=[*zoom, 106, 64] if zoom else None, note=note))
ORIG = ('元の画像', IMG); Z = (100, 25)
r = lambda v, n=2: f'{v:+.{n}f}'

def rgb3(name, transform, cfg, force, label, params, zoom=None, lines=False, seed=1, note=''):
    """force: (low, high) lists of forced fractions for _uniform; label(drawn values) -> text."""
    fn, panels, vals = lambda x: R.augment_rgb(x, cfg), [ORIG], []
    for tag, f, s in (('', force[0], 0), ('', force[1], 0), ('例:', None, seed)):
        im, v = draw(fn, s, f or ()); panels.append((tag + label(v), im)); vals.append([round(q, 4) for q in v])
    strip(name, transform, panels, dict(ends=0, typical=seed), params, zoom, lines, note=note)

# draw order in augment_rgb: angle, scale, tx, ty, then the color factors (one per op in random order), gamma, then degradations
rgb3('01_shift', '平行移動 random_affine', replace(OFF, shift_x=RGB.shift_x, shift_up=RGB.shift_up, shift_down=RGB.shift_down),
     ([None, None, 0, 0], [None, None, 1, 1]), lambda v: f'横 {r(v[2],1)} px・縦 {r(v[3],1)} px', dict(shift_x=RGB.shift_x, shift_up=RGB.shift_up, shift_down=RGB.shift_down), Z, True, 6)
rgb3('02_rotate', '回転 random_affine', replace(OFF, rotate_deg=RGB.rotate_deg), ([0], [1]), lambda v: f'回転 {r(v[0])}°', dict(rotate_deg=RGB.rotate_deg, anchor=RGB.anchor), Z, True, 2)
rgb3('03_scale', '拡大縮小 random_affine', replace(OFF, scale=RGB.scale), ([None, 0], [None, 1]), lambda v: f'拡大縮小 {v[1]:.3f} 倍', dict(scale=RGB.scale, anchor=RGB.anchor), Z, True, 2)
for name, jp, key, width, seed in (('04_brightness', '明るさ', 'brightness', RGB.brightness, 8), ('05_contrast', 'コントラスト', 'contrast', RGB.contrast, 6),
                                   ('06_saturation', '彩度', 'saturation', RGB.saturation, 3), ('07_hue', '色相', 'hue', RGB.hue, 7)):
    centre = 0. if key == 'hue' else 1.
    def pick(v, c=centre):       # the only factor that is not at its identity value
        return next((q for q in v[4:8] if abs(q - c) > 1e-9 and (c == 0. or q != 0.)), c)
    lab = (lambda v, j=jp: f'{j} {pick(v)*360:+.1f}°') if key == 'hue' else (lambda v, j=jp: f'{j} {pick(v):.2f} 倍')
    rgb3(name, f'{jp} random_color', replace(OFF, **{key: width}), ([None] * 4 + [0] * 4, [None] * 4 + [1] * 4), lab, {key: width}, seed=seed)
rgb3('08_gamma', 'ガンマ random_color', replace(OFF, gamma=RGB.gamma), ([None] * 8 + [0], [None] * 8 + [1]), lambda v: f'ガンマ {v[8]:.2f}', dict(gamma=RGB.gamma), seed=2)

cfg = replace(OFF, channel_gain=RGB.channel_gain); panels = [ORIG]
for tag, g, s in (('', [1., .5, 0.], 0), ('', [0., .5, 1.], 0), ('例:', None, 1)):
    im, _ = draw(lambda x: R.augment_rgb(x, cfg), s, gain=g)
    q = 1 + (Torch.gain.flatten() * 2 - 1) * cfg.channel_gain
    panels.append((tag + 'R{:.2f} G{:.2f} B{:.2f}'.format(*q.tolist()), im))
strip('09_channel_gain', 'ホワイトバランス(RGB ごとの倍率) random_color', panels, dict(ends=0, typical=1), dict(channel_gain=RGB.channel_gain), note='ends: R high/B low and R low/B high')

rgb3('10_blur', 'ぼかし random_degrade', replace(OFF, p_blur=1., blur_sigma=RGB.blur_sigma), ([None] * 9 + [0], [None] * 9 + [1]), lambda v: f'ぼかし σ={v[9]:.2f} px', dict(blur_sigma=RGB.blur_sigma, p_blur=RGB.p_blur), Z, seed=2)
rgb3('11_noise', 'ノイズ random_degrade', replace(OFF, p_noise=1., noise_std=RGB.noise_std), ([None] * 9 + [0], [None] * 9 + [1]), lambda v: f'ノイズ σ={v[9]:.3f}(255段階で{v[9]*255:.1f})', dict(noise_std=RGB.noise_std, p_noise=RGB.p_noise), Z, seed=3)
rgb3('12_jpeg', 'JPEG 圧縮 random_degrade', replace(OFF, p_jpeg=1., jpeg_quality=RGB.jpeg_quality), ([None] * 9 + [1], [None] * 9 + [0]), lambda v: f'JPEG 品質 {round(v[9])}', dict(jpeg_quality=RGB.jpeg_quality, p_jpeg=RGB.p_jpeg), Z, seed=3)

# shadow: drawn after the affine (4 draws): coverage, softness, darkness
rgb3('13_shadow', '影 random_shadow', replace(OFF, p_shadow=1.), ([None] * 4 + [0, None, 1], [None] * 4 + [1, None, 0]),
     lambda v: f'影 明るさ{v[6]:.2f}倍・面積{v[4]*100:.0f}%', dict(shadow_darkness=RGB.shadow_darkness, shadow_softness=RGB.shadow_softness, coverage=(.15, .5), p_shadow=RGB.p_shadow), seed=4)

def region(name, jp, key, seeds):
    panels, lo_hi = [ORIG], getattr(MASK, f'{key}_value')
    for tag, f, s in (('', [None, 0], seeds[0]), ('', [None, 1], seeds[1]), ('例:', None, seeds[2])):
        im, v = draw(lambda x: M.augment_regions(x, MASKS, replace(MOFF, **{f'p_{key}': 1.})), s, f or ())
        panels.append((f'{tag}{jp} 彩度{v[0]:.2f}・明度{v[1]:.2f}', im))
    strip(name, f'{jp}の色替え augment_regions', panels, dict(low=seeds[0], high=seeds[1], typical=seeds[2]),
          {f'p_{key}': getattr(MASK, f'p_{key}'), f'{key}_value': lo_hi, f'{key}_saturation': getattr(MASK, f'{key}_saturation')}, note='ends = lowest / highest value (brightness); hue and saturation random')
region('14_garment_color', '靴下', 'garment', (1, 2, 5)); region('15_body_color', '足', 'body', (1, 2, 3))
panels = [ORIG]; bg = lambda tex: (lambda x: M.augment_regions(x, MASKS, replace(MOFF, p_background=1., p_background_texture=tex)))
for tag, tex, f, s in (('単色', 0., [None, 0], 1), ('単色', 0., [None, 1], 2), ('例:模様', 1., None, 3)):
    im, v = draw(bg(tex), s, f or ()); panels.append((f'{tag} 明度{v[-1]:.2f}', im))
strip('16_background_color', '背景の色替え augment_regions', panels, dict(low=1, high=2, typical=3),
      dict(p_background=MASK.p_background, p_background_texture=MASK.p_background_texture, background_value=MASK.background_value), note='solid low / solid high / texture (50:50 solid or texture)')

def occ(name, jp, on, off, n_key, a_key, seeds):
    panels = [ORIG]; a = getattr(OCC, a_key)
    for tag, c, s in ((f'{jp} 1個・各{a[0]*100:.0f}%', dict(zip((n_key, a_key), ((1, 1), (a[0], a[0])))), seeds[0]),
                      (f'{jp} 2個・各{a[1]*100:.0f}%', dict(zip((n_key, a_key), ((2, 2), (a[1], a[1])))), seeds[1]), (None, {}, seeds[2])):
        im, v = draw(lambda x: M.occlude(x, MASKS, replace(OCC, **{on: 1., off: 0.}, **c)), s)
        panels.append((tag or f'例:{jp}', im))
    strip(name, f'{jp} occlude', panels, dict(weak=seeds[0], strong=seeds[1], typical=seeds[2]),
          {on: getattr(OCC, on), n_key: getattr(OCC, n_key), a_key: a, 'gripper_margin': OCC.gripper_margin, 'interaction_margin': OCC.interaction_margin},
          note='area = share of the image per shape before the protected region (gripper + garment-body contact) is cut out')
occ('17_erase', '矩形の消去', 'p_erase', 'p_distractor', 'erase_count', 'erase_area', (3, 6, 4))
occ('18_distractor', '物体の貼り付け', 'p_distractor', 'p_erase', 'distractor_count', 'distractor_area', (3, 6, 4))

def scene(name, e, t, seed, title):
    im, masks = load(e, t); st = states[e, :lengths[e]]; np_masks = {k: v.numpy() for k, v in masks.items()}
    s = seed
    while (plan := SHIFT.plan(st, t, np.random.RandomState(s))) is None: s += 1    # p = 0.5 gate
    typical, holding, free = plan; panels = [('元の画像', im)]; dx, dy = SHIFT.range; labels = {}
    for tag, sh in (('', np.array([-dx, -dy])), ('', np.array([dx, dy])), ('例:', typical)):
        out, _ = SHIFT.edit(im.copy(), np_masks, sh, holding)
        panels.append((f'{tag}横 {r(sh[0],1)}・縦 {r(sh[1],1)} px', out))
        labels[f'{sh[0]:.1f},{sh[1]:.1f}'] = {a: np.rad2deg(SHIFT.K[a] @ sh).round(1).tolist() for a in SHIFT.K}
    strip(name, title, panels, dict(ends=None, typical=s), dict(CONF['scene_shift'], holding=holding, free_frames_until_close=free, arm_target_change_deg=labels), source=(e, t))
scene('19_scene_shift_reach', EP, T, 5, '人体・衣服の移動 SceneShift.edit(両手とも把持前)')
scene('20_scene_shift_left_holding', EP2, T2, 7, '人体・衣服の移動 SceneShift.edit(左手が把持中:左腕も一緒に動く)')

# --- everything on: the real EpisodicDataset.__getitem__ with the real probabilities --------------
pattern = EmptyPattern(str(RUN / 'tactile_empty_pattern.npz'))
ds = U.EpisodicDataset(DATA, ['camera_right'], U.get_norm_stats(DATA, pattern), 'train', 50, rgb_aug=RGB, mask_aug=MASK, occlusion_aug=OCC,
                       tactile_aug=TAC, scene_shift=SHIFT, empty_pattern=pattern)
applied = {}
def spy(mod, name, tag):
    f = getattr(mod, name)
    def g(*a, **k):
        out = f(*a, **k)
        if tag == 'scene_shift': applied[tag] = None if out is None else [round(float(x), 1) for x in out[0]]
        else: applied[tag] = applied.get(tag, 0) + 1
        return out
    setattr(mod, name, g)
spy(SHIFT, 'plan', 'scene_shift'); spy(M, 'recolor', 'recolor_calls'); spy(R, 'random_affine', 'geometry_and_color'); spy(R, 'random_shadow', 'shadow'); spy(R, 'encode_jpeg', 'jpeg')
plain_occ = U.occlude
def occ_spy(x, *a, **k):
    out = plain_occ(x, *a, **k); applied['occlusion'] = bool((out != x).any()); return out
U.occlude = occ_spy
plain_randint, panels, log, seeds = np.random.randint, [ORIG], {}, (21, 22, 23)
for i, s in enumerate(seeds):
    torch.manual_seed(s); np.random.seed(s); applied.clear()
    np.random.randint = lambda *a, **k: T
    try: im = array(ds[EP][0][0])
    finally: np.random.randint = plain_randint
    panels.append((f'すべて適用 例{i + 1}', im)); log[s] = dict(applied)
strip('21_all_together', 'EpisodicDataset.__getitem__(④と同じ設定・確率・順番)', panels, list(seeds), dict(applied=log), note='real probabilities, so not every transform fires in every draw')
json.dump(manifest, open(OUT / 'manifest.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
for m in manifest: print(m['file'], m['kb'], m['panels'][1:])
print(log)

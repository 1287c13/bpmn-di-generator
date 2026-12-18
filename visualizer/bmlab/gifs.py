"""Склейка кадров в GIF."""
from PIL import Image, ImageChops


def _content_bbox(frames, margin=10):
    """Общая рамка содержимого (по всем кадрам): белые поля обрезаются."""
    bbox = None
    for f in frames:
        bg = Image.new('RGB', f.size, (255, 255, 255))
        b = ImageChops.difference(f, bg).getbbox()
        if b:
            bbox = b if bbox is None else (
                min(bbox[0], b[0]), min(bbox[1], b[1]),
                max(bbox[2], b[2]), max(bbox[3], b[3]))
    if not bbox:
        return None
    w, h = frames[0].size
    l, t, r, b = bbox
    return (max(0, l - margin), max(0, t - margin),
            min(w, r + margin), min(h, b + margin))


def prepare_frames(shot_paths, width=None, crop=True):
    """Кадры одинакового размера: обрезка белых полей + масштаб."""
    frames = [Image.open(p).convert('RGB') for p in shot_paths]
    if crop:
        bbox = _content_bbox(frames)
        if bbox:
            frames = [f.crop(bbox) for f in frames]
    if width:
        resized = []
        for f in frames:
            if f.width != width:
                h = int(round(f.height * width / f.width))
                f = f.resize((width, h), Image.LANCZOS)
            resized.append(f)
        frames = resized
    return frames


def save_gif(frames, out_path, durations, colors=128):
    # одна палитра на все кадры (по последнему): иначе разнобой палитр
    # убивает межкадровое сжатие GIF
    base = frames[-1].quantize(colors=colors, method=Image.MEDIANCUT)
    pal = [f.quantize(palette=base, dither=Image.NONE) for f in frames]
    pal[0].save(out_path, save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True)
    return out_path



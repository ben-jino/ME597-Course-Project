"""Augmentation example tiles for the deck, from IP102 photo 44631 (spotted lanternfly).
    python scripts/augmentation_examples.py Data/ip102_v1.1/images/44631.jpg reports/figures
Mirrors src/data.py: standard = RandomResizedCrop(scale 0.35-1) + HFlip + ColorJitter(0.2, 0.2, 0.2);
strong = RandomResizedCrop(scale 0.2-1) + HFlip + VFlip + TrivialAugmentWide (one random op per photo)."""
import sys
from PIL import Image, ImageEnhance, ImageOps

SRC, OUT, N = sys.argv[1], sys.argv[2], 448
im = Image.open(SRC).convert("RGB")
W, H = im.size


def eval_view(img):
    s = 256 / min(img.size)
    r = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.BICUBIC)
    x, y = (r.size[0] - 224) // 2, (r.size[1] - 224) // 2
    box = [round(v / s) for v in (x, y, x + 224, y + 224)]
    return img.crop(box).resize((N, N), Image.BICUBIC)


def rrc(img, box):
    return img.crop(box).resize((N, N), Image.BICUBIC)


def jitter(img, b, c, s):
    img = ImageEnhance.Brightness(img).enhance(b)
    img = ImageEnhance.Contrast(img).enhance(c)
    return ImageEnhance.Color(img).enhance(s)


base = eval_view(im)
area = lambda box: (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
crop_std = (460, 60, 1114, 628)
crop_mix = (400, 100, 1000, 640)
crop_strong = (590, 170, 1008, 635)
for nm, b in [("std", crop_std), ("mix", crop_mix), ("strong", crop_strong)]:
    print(nm, f"area {area(b):.2f}, ratio {(b[2]-b[0])/(b[3]-b[1]):.2f}")
tiles = {
    "aug_original": base,
    "aug_crop": rrc(im, crop_std),
    "aug_mirror": ImageOps.mirror(base),
    "aug_colour": jitter(base, 1.2, 0.8, 1.2),
    "aug_all": jitter(ImageOps.mirror(rrc(im, crop_mix)), 0.8, 1.2, 0.8),
    "aug_tight": rrc(im, crop_strong),
    "aug_vflip": ImageOps.flip(base),
    "aug_rotate": base.rotate(40, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
    "aug_shear": base.transform((N, N), Image.AFFINE, (1, 0.35, 0, 0, 1, 0), resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
    "aug_solarize": ImageOps.solarize(base, 128),
}
for k, v in tiles.items():
    v.save(f"{OUT}/{k}.jpg", quality=90)
print("saved", len(tiles))

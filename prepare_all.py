"""Kör Nokta - Modül 1: Veri hazırlama (tek seferde, baştan sona).

Kaggle'da "kor-nokta-veri" notebook'unda Save & Run All ile çalıştırılır.
Çıktı (/kaggle/working) kalıcı olur ve diğer notebook'lara "Input" olarak eklenir.

Yaptıkları:
  1. LLVIP, ExDark ve COCO val2017'yi resmi kaynaklarından indirir
  2. Mac'in gizli dosyalarını (__MACOSX, ._*) temizler
  3. Üç veri setini YOLO formatına çevirir (seed=42 ile alt küme seçimi)
  4. Seçim listelerini, data yaml dosyalarını ve COCO test etiketlerini yazar
  5. Ham indirmeleri siler (çıktı boyutunu küçük tutmak için)
"""
import json
import os
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np
import yaml

W_DIR = '/kaggle/working'
RAW = f'{W_DIR}/raw'
DS = f'{W_DIR}/datasets'
CFG = f'{W_DIR}/configs'
SEED = 42

# COCO'nun 80 sınıf adı, YOLO sırasıyla (0-79). Üç veri seti de bu numaraları kullanır.
COCO_NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
              'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
              'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
              'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
              'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
              'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
              'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
              'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
              'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
              'hair drier', 'toothbrush']

EXDARK_TO_COCO = {'Bicycle': 1, 'Boat': 8, 'Bottle': 39, 'Bus': 5, 'Car': 2, 'Cat': 15,
                  'Chair': 56, 'Cup': 41, 'Dog': 16, 'Motorbike': 3, 'People': 0, 'Table': 60}


def sh(cmd):
    print('$', cmd)
    subprocess.run(cmd, shell=True, check=True)


def write_yaml(name):
    cfg = {'path': f'{DS}/{name}', 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
           'names': {i: n for i, n in enumerate(COCO_NAMES)}}
    with open(f'{CFG}/{name}.yaml', 'w') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)


def write_split_lists(name, splits):
    for split, names in splits.items():
        with open(f'{CFG}/splits/{name}_{split}.txt', 'w') as f:
            f.write('\n'.join(names))


def make_dirs(root):
    for split in ('train', 'val', 'test'):
        os.makedirs(f'{root}/images/{split}', exist_ok=True)
        os.makedirs(f'{root}/labels/{split}', exist_ok=True)


# ---------------------------------------------------------------- 1. indirme
def download():
    os.makedirs(RAW, exist_ok=True)
    os.chdir(RAW)
    sh('pip install -q gdown pycocotools')
    # COCO val2017
    sh('wget -q http://images.cocodataset.org/zips/val2017.zip')
    sh('wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip')
    sh('unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && rm val2017.zip annotations_trainval2017.zip')
    # ExDark (resmi Drive bağlantıları)
    sh('gdown 1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx -O exdark_images.zip')
    sh('gdown 1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i -O exdark_gt.zip')
    sh('wget -q https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt')
    sh('unzip -q exdark_images.zip -d exdark && unzip -q exdark_gt.zip -d exdark_gt && rm exdark_images.zip exdark_gt.zip')
    # LLVIP (onay e-postasındaki Drive bağlantısı); sadece görünür ışık + etiketler
    sh('gdown 1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv -O llvip.zip')
    sh('unzip -q llvip.zip "*visible/*" "*Annotations/*" -d llvip && rm llvip.zip')
    # Mac'in gizli kopya dosyaları
    sh('find exdark exdark_gt llvip -type d -name "__MACOSX" -prune -exec rm -rf {} +')
    sh('find exdark exdark_gt llvip -name "._*" -delete')


# ---------------------------------------------------------------- 2. LLVIP
def voc_to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    W = float(root.find('size/width').text)
    H = float(root.find('size/height').text)
    lines = []
    for obj in root.findall('object'):
        if obj.find('name').text != 'person':
            continue
        x1 = float(obj.find('bndbox/xmin').text)
        y1 = float(obj.find('bndbox/ymin').text)
        x2 = float(obj.find('bndbox/xmax').text)
        y2 = float(obj.find('bndbox/ymax').text)
        cx, cy, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
        cx, cy, w, h = [min(max(v, 0.0), 1.0) for v in (cx, cy, w, h)]
        lines.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return lines


def prepare_llvip():
    root = f'{RAW}/llvip/LLVIP'
    out = f'{DS}/llvip'
    train_all = sorted(os.listdir(f'{root}/visible/train'))
    test_all = sorted(os.listdir(f'{root}/visible/test'))
    random.seed(SEED)
    random.shuffle(train_all)
    random.shuffle(test_all)
    splits = {'train': train_all[:4000], 'val': train_all[4000:4500], 'test': test_all[:1000]}
    make_dirs(out)
    for split, names in splits.items():
        src = 'train' if split in ('train', 'val') else 'test'
        for name in names:
            stem = os.path.splitext(name)[0]
            shutil.copy(f'{root}/visible/{src}/{name}', f'{out}/images/{split}/{name}')
            with open(f'{out}/labels/{split}/{stem}.txt', 'w') as f:
                f.write('\n'.join(voc_to_yolo(f'{root}/Annotations/{stem}.xml')))
        print('LLVIP', split, len(names))
    write_split_lists('llvip', splits)
    write_yaml('llvip')


# ---------------------------------------------------------------- 3. ExDark
def exdark_to_yolo(txt_path, W, H):
    lines = []
    for line in open(txt_path):
        if line.startswith('%'):
            continue
        parts = line.split()
        if len(parts) < 5 or parts[0] not in EXDARK_TO_COCO:
            continue
        cls = EXDARK_TO_COCO[parts[0]]
        l, t, w, h = map(float, parts[1:5])
        cx, cy, bw, bh = (l + w / 2) / W, (t + h / 2) / H, w / W, h / H
        cx, cy, bw, bh = [min(max(v, 0.0), 1.0) for v in (cx, cy, bw, bh)]
        lines.append(f'{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
    return lines


def prepare_exdark():
    out = f'{DS}/exdark'
    img_path, ann_path = {}, {}
    for root, _, files in os.walk(f'{RAW}/exdark/ExDark'):
        for fn in files:
            img_path[fn.lower()] = os.path.join(root, fn)
    for root, _, files in os.walk(f'{RAW}/exdark_gt/ExDark_Annno'):
        for fn in files:
            if fn.endswith('.txt'):
                ann_path[fn[:-4].lower()] = os.path.join(root, fn)
    print('ExDark görüntü/etiket:', len(img_path), len(ann_path))

    groups = defaultdict(list)
    meta = {}
    with open(f'{RAW}/imageclasslist.txt') as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            name, cls, light, inout, split_id = p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4])
            groups[(split_id, cls)].append(name)
            meta[name] = (cls, light, inout, split_id)

    random.seed(SEED)
    per_class = {'val': 42, 'test': 83}
    splits = {'train': [], 'val': [], 'test': []}
    for split, sid in {'train': 1, 'val': 2, 'test': 3}.items():
        for cls in range(1, 13):
            names = sorted(groups[(sid, cls)])
            splits[split] += names if split == 'train' else random.sample(names, per_class[split])

    make_dirs(out)
    skipped = []
    for split, names in splits.items():
        kept = []
        for name in names:
            key = name.lower()
            if key not in img_path or key not in ann_path:
                skipped.append(name)
                continue
            img = cv2.imread(img_path[key])
            if img is None:
                skipped.append(name)
                continue
            H, W = img.shape[:2]
            stem, ext = os.path.splitext(name)
            shutil.copy(img_path[key], f'{out}/images/{split}/{stem}{ext.lower()}')
            with open(f'{out}/labels/{split}/{stem}.txt', 'w') as f:
                f.write('\n'.join(exdark_to_yolo(ann_path[key], W, H)))
            kept.append(name)
        splits[split] = kept
        print('ExDark', split, len(kept))
    print('ExDark atlanan:', len(skipped), skipped[:10])
    with open(f'{CFG}/splits/exdark_skipped.txt', 'w') as f:
        f.write('\n'.join(skipped))
    # Işık türü ve iç/dış mekan bilgisi: 5. gün analizinde kullanılabilir
    with open(f'{CFG}/exdark_meta.csv', 'w') as f:
        f.write('image,class,light,inout,official_split\n')
        for name, (c, lt, io, s) in meta.items():
            f.write(f'{name},{c},{lt},{io},{s}\n')
    write_split_lists('exdark', splits)
    write_yaml('exdark')


# ---------------------------------------------------------------- 4. COCO
def prepare_coco():
    from pycocotools.coco import COCO
    out = f'{DS}/coco'
    coco = COCO(f'{RAW}/annotations/instances_val2017.json')
    cat_to_yolo = {c: i for i, c in enumerate(sorted(coco.getCatIds()))}

    valid = []
    for img_id in sorted(coco.getImgIds()):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
        if any(isinstance(a['segmentation'], list) and a['segmentation'] for a in anns):
            valid.append(img_id)
    print('COCO uygun görüntü:', len(valid))
    random.seed(SEED)
    random.shuffle(valid)
    splits = {'train': valid[:3000], 'val': valid[3000:3500], 'test': valid[3500:4500]}

    def to_yolo_seg(ann, W, H):
        polys = [p for p in ann['segmentation'] if len(p) >= 6]
        if not polys:
            return None
        pts = np.array(max(polys, key=len), dtype=float).reshape(-1, 2)
        pts[:, 0] /= W
        pts[:, 1] /= H
        pts = pts.clip(0, 1)
        return f"{cat_to_yolo[ann['category_id']]} " + ' '.join(f'{v:.6f}' for v in pts.flatten())

    make_dirs(out)
    for split, ids in splits.items():
        for img_id in ids:
            info = coco.loadImgs(img_id)[0]
            W, H = info['width'], info['height']
            fn = info['file_name']
            shutil.copy(f'{RAW}/val2017/{fn}', f'{out}/images/{split}/{fn}')
            anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
            lines = [l for l in (to_yolo_seg(a, W, H) for a in anns if isinstance(a['segmentation'], list)) if l]
            with open(f'{out}/labels/{split}/{os.path.splitext(fn)[0]}.txt', 'w') as f:
                f.write('\n'.join(lines))
        print('COCO', split, len(ids))

    test_ids = set(splits['test'])
    gt = {'images': [im for im in coco.dataset['images'] if im['id'] in test_ids],
          'annotations': [a for a in coco.dataset['annotations'] if a['image_id'] in test_ids],
          'categories': coco.dataset['categories']}
    with open(f'{CFG}/coco_test_gt.json', 'w') as f:
        json.dump(gt, f)
    write_split_lists('coco', {s: [coco.loadImgs(i)[0]['file_name'] for i in ids] for s, ids in splits.items()})
    write_yaml('coco')


# ---------------------------------------------------------------- çalıştır
if __name__ == '__main__':
    os.makedirs(f'{CFG}/splits', exist_ok=True)
    download()
    prepare_llvip()
    prepare_exdark()
    prepare_coco()
    shutil.rmtree(RAW)  # ham indirmeler artık gereksiz
    os.chdir(W_DIR)
    sh(f'du -sh {DS}/* {CFG}')
    print('VERİ HAZIRLAMA BİTTİ')

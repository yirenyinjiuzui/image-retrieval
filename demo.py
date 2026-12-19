"""Generate a self-contained HTML viewer with real search results."""
import argparse
import base64
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

from fixtures import LABELS, samples
from retrieval import Index


def image_uri(image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Cannot encode image")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def decode(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 8:
        raise ValueError(f"Expected a readable image at least 8 px per side in {path}")
    ratio = min(1., 1024 / max(image.shape[:2]))
    if ratio * min(image.shape[:2]) < 8:
        raise ValueError("Image too narrow after scaling")
    if ratio < 1.:
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return image


def build(targets, gallery, choices, example=True):
    index = Index(gallery)
    runs = []
    for name, ids in choices:
        matches = index.search([targets[i] for i in ids])
        runs.append(dict(name=escape(name), ids=ids, matches=matches))
    data = dict(example=example, queries=list(map(image_uri, targets)),
                ratios=[image.shape[1]/image.shape[0] for image in gallery],
                images=list(map(image_uri, gallery)), runs=runs)
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    return template.replace('@@PAYLOAD@@', json.dumps(data, allow_nan=False, separators=(',', ':')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, help="Directory of up to 100 images")
    parser.add_argument('--query', type=Path, nargs='+', help="One or two cropped targets")
    parser.add_argument('--out', type=Path, help="New HTML path. Required for private images.")
    args = parser.parse_args()
    if bool(args.gallery) != bool(args.query):
        parser.error("Use --gallery and --query together")
    if args.gallery:
        if not args.out or len(args.query) > 2:
            parser.error("Choose an output path and one or two crops")
        paths = sorted(p for p in args.gallery.iterdir()
                       if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
        if not 1 <= len(paths) <= 100:
            parser.error("Choose a gallery of 1 to 100 images")
        crops = [decode(p) for p in args.query]
        choices = [('A + B' if len(crops)==2 else 'A', list(range(len(crops))))]
        page = build(crops, [decode(p) for p in paths], choices, example=False)
    else:
        crops, images = samples()
        choices = [('ALTO + TIDE', [0,1])] + [(LABELS[i], [i]) for i in range(4)]
        page = build(crops, images, choices)
    out = args.out or Path('local.html')
    if out.suffix.lower() != '.html':
        parser.error("Choose an .html output path")
    with out.open('x', encoding='utf-8', newline='\n') as f:
        f.write(page)
    print(f"Open {out} in your browser. It embeds copies of all input images.")


if __name__ == '__main__':
    main()

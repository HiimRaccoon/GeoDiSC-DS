"""BLIP train captions and deterministic local extractive suffix summaries."""
import re
import time
from collections import Counter

import torch
from PIL import Image, ImageOps

from .common import (atomic_json, complete, context, read_json, require_complete,
                     source_path, train_inputs)


def run(deployment):
    started = time.monotonic()
    p, c, out = context(deployment)
    require_complete(out, 'prepare')
    rows, groups, _ = train_inputs(p, out)
    from transformers import BlipForConditionalGeneration, BlipProcessor
    model_path = p['caption_model']
    processor = BlipProcessor.from_pretrained(model_path, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(model_path, local_files_only=True,
                                                        torch_dtype=torch.float16).to('cuda').eval()
    target = out / 'captions'
    target.mkdir(exist_ok=True)
    captions_file = target / 'train.json'
    records = read_json(captions_file) if captions_file.exists() else {}
    valid = {r['image_id'] for r in rows}
    if not set(records) <= valid:
        raise ValueError('non-train caption record')
    pending = [r for r in rows if r['image_id'] not in records]
    batch_size = c['caption']['batch_size']
    with torch.inference_mode():
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            images = []
            for row in batch:
                with Image.open(source_path(p, row)) as image:
                    images.append(ImageOps.exif_transpose(image).convert('RGB'))
            inputs = processor(images=images, return_tensors='pt').to('cuda', torch.float16)
            captions = processor.batch_decode(model.generate(**inputs, max_new_tokens=40, do_sample=False),
                                              skip_special_tokens=True)
            records.update({r['image_id']: text for r, text in zip(batch, captions)})
            if start % (batch_size * 100) == 0:
                atomic_json(captions_file, records)
                print(f'caption {len(records)}/{len(rows)}', flush=True)
    atomic_json(captions_file, records)
    # Extract frequent whole caption descriptions. No external language-model calls.
    names = sorted((g['class_name'] for g in groups), key=len, reverse=True)
    frequency = Counter()
    for caption in records.values():
        text = caption.lower().strip().strip('.')
        for name in names:
            text = re.sub(r'\b' + re.escape(name.lower()) + r'\b', '', text)
        text = re.sub(r'^(a (photo|picture|photograph) of |there is |this is )', '', text)
        text = re.sub(r'\s+', ' ', text).strip(' ,.')
        if text and len(text.split()) >= 4:
            frequency['showing ' + text] += 1
    top = sorted(frequency, key=lambda text: (-frequency[text], text))[:c['generation']['suffixes']]
    if not top:
        raise ValueError('empty suffix bank')
    suffix_file = target / 'suffixes.json'
    atomic_json(suffix_file, {'method': 'train-only BLIP caption frequency extractive summary',
                             'captions': len(records), 'suffixes': top,
                             'frequencies': {t: frequency[t] for t in top}})
    complete(out, 'caption', started, [captions_file, suffix_file])

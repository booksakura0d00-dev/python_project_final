"""将课程案例和自建图文对编成同一个索引，编号由记录顺序决定。"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from clip import CLIP

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "gallery" / "features.npz"


def load_records():
    demo = ROOT / "demo_data"
    custom = ROOT / "gallery"
    rows = []
    if (demo / "cases.json").exists():
        cases = json.loads((demo / "cases.json").read_text(encoding="utf-8"))
        for item in cases["gallery"]:
            rows.append(dict(item, path=demo / item["image"], group="demo"))

    for item in json.loads((custom / "records.json").read_text(encoding="utf-8")):
        path = (custom / item["image"]).resolve()
        if custom.resolve() not in path.parents or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError(f"请使用 gallery 目录中的图片：{item['image']}")
        text = f"{item['caption']} {item['headline']}".strip()
        if not text:
            raise ValueError(f"缺少文字描述：{item['image']}")
        rows.append(dict(item, path=path, group="custom", text=text))
    if not rows:
        raise ValueError("图库为空，请添加图文记录。")
    for number, row in enumerate(rows, 1):
        row["id"] = number
    return rows


def signature(rows):
    """图片、文字、顺序、权重或编码代码有变化时重建缓存。"""
    digest = hashlib.sha256()
    for name in ("openclip.npz", "clip.py", "image_encoder.py", "text_encoder.py",
                 "helpers.py", "preprocess_image.py", "preprocess_text.py"):
        with (ROOT / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    for row in rows:
        digest.update(hashlib.sha256(row["path"].read_bytes()).digest())
        digest.update(hashlib.sha256(row["text"].encode("utf-8")).digest())
    return digest.hexdigest()


def features(model, rows, rebuild=False):
    key = signature(rows)
    if CACHE.exists() and not rebuild:
        try:
            with np.load(CACHE, allow_pickle=False) as cache:
                if str(cache["signature"]) == key:
                    photos, texts = cache["images"], cache["texts"]
                    if photos.shape == texts.shape == (len(rows), 512):
                        return photos, texts
        except (BadZipFile, ValueError, OSError, KeyError, EOFError):
            pass  # 缓存可以由原始记录重新生成。

    print(f"正在编码 {len(rows)} 对图文，首次启动需要一些时间。", flush=True)
    photos = np.concatenate([model.encode_image(row["path"]) for row in rows])
    # 文本分批处理，避免扩充图库后一次构造过大的注意力矩阵。
    batches = []
    for start in range(0, len(rows), 16):
        batches.append(model.encode_text([r["text"] for r in rows[start:start + 16]]))
    texts = np.concatenate(batches)
    with NamedTemporaryFile(dir=CACHE.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
    try:
        np.savez(temp, images=photos, texts=texts, signature=key)
        os.replace(temp, CACHE)
    finally:
        temp.unlink(missing_ok=True)
    return photos, texts


class Gallery:
    def __init__(self, rebuild=False):
        self.model = CLIP()
        self.rows = load_records()
        self.images, self.texts = features(self.model, self.rows, rebuild)

    def search(self, group, *, text=None, image=None):
        if (text is None) == (image is None):
            raise ValueError("请选择一种输入方式。")
        indices = [i for i, row in enumerate(self.rows)
                   if group == "all" or row["group"] == group]
        if not indices:
            raise ValueError("这个图库没有候选项。")
        # 分数矩阵始终以图片为行、文字为列，查询方向决定取行还是取列。
        if text is not None:
            query = self.model.encode_text(text)
            scores = self.model.similarity(self.images[indices], query)[:, 0]
        else:
            query = self.model.encode_image(image)
            scores = self.model.similarity(query, self.texts[indices])[0]
        order = self.model.rank(scores)
        ranked = [{"id": self.rows[indices[i]]["id"], "score": float(scores[i])} for i in order]
        return ranked, [self.rows[i]["id"] for i in indices], scores


if __name__ == "__main__":
    gallery = Gallery(rebuild=True)
    print("图像特征", gallery.images.shape, "文本特征", gallery.texts.shape)

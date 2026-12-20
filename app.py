"""本地双向检索服务。默认只在本机访问，上传的图片只在请求期间使用。"""
import base64
import os
from contextlib import asynccontextmanager
from io import BytesIO
from threading import Lock
from typing import Literal, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matplotlib.figure import Figure
from PIL import Image, UnidentifiedImageError

from gallery import Gallery, ROOT

static = ROOT / "static"
compute = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.gallery = Gallery()
    yield


app = FastAPI(title="拾景 · 图文检索", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=static), name="static")


@app.get("/")
def index():
    return FileResponse(static / "index.html")


@app.get("/api/gallery")
def records():
    keys = ("id", "caption", "headline", "group", "credit")
    return [{key: row.get(key) for key in keys} for row in app.state.gallery.rows]


def find_image(number):
    rows = app.state.gallery.rows
    if not 1 <= number <= len(rows):
        raise HTTPException(404, "没有这张照片。")
    return rows[number - 1]["path"]


@app.get("/photos/{number}")
def photo(number: int):
    return FileResponse(find_image(number))


def score_chart(ids, scores, best):
    """图按图库编号排列，只有卡片按相似度排序。"""
    figure = Figure(figsize=(6.4, 2.35), dpi=160)
    ax = figure.subplots()
    figure.subplots_adjust(left=.09, bottom=.17, right=.99, top=.95)
    colors = ["#5843ce" if i == best else "#c5bff5" for i in ids]
    bars = ax.bar([f"{i:02}" for i in ids], scores, width=.64, color=colors)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#eeeef4")
    ax.tick_params(length=0, colors="#666579", pad=6, labelsize=10)
    ax.locator_params(axis="y", nbins=4)
    ax.margins(x=.02, y=.19)
    if len(ids) > 16:
        ax.set_xticks(range(0, len(ids), (len(ids) + 15) // 16))
    for number, bar in zip(ids, bars):
        if number == best:
            y = bar.get_height()
            ax.annotate(f"{y:.3f}", (bar.get_x() + bar.get_width()/2, y),
                        xytext=(0, 4 if y >= 0 else -4), textcoords="offset points",
                        ha="center", va="bottom" if y >= 0 else "top",
                        color="#4936bb", fontsize=10, weight="bold")
    buf = BytesIO()
    figure.savefig(buf, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def read_upload(upload):
    data = upload.file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "请上传 10 MB 以内的图片。")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as picture:
            if picture.width * picture.height > 24000000 or max(picture.size) > 50 * min(picture.size):
                raise HTTPException(400, "图片尺寸过大或过长，请先裁剪。")
            picture.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise HTTPException(400, "图片无法读取，请选择有效的 JPG、PNG 或 WebP。") from exc
    return BytesIO(data)


@app.post("/api/search")
def search(group: Literal["demo", "custom", "all"] = Form("all"),
           text: str = Form(""), image: Optional[UploadFile] = File(None),
           number: Optional[int] = Form(None)):
    text = text.strip()
    if sum((bool(text), image is not None, number is not None)) != 1:
        raise HTTPException(400, "请输入文字，或选择一张图片。")
    if len(text) > 500:
        raise HTTPException(400, "请把描述缩短到 500 个字符以内。")
    # 共用一次加载的模型。串行执行 CPU 推理和绘图，避免并发请求耗尽内存。
    with compute:
        source = find_image(number) if number is not None else None
        if image is not None:
            source = read_upload(image)
        try:
            ranked, ids, scores = app.state.gallery.search(group, text=text or None, image=source)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ranked": ranked, "chart": score_chart(ids, scores, ranked[0]["id"])}

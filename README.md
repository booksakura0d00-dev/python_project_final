# P4 · NumPy 图文编码与双向检索

本次实验复用我在 P1 中完成的图像编码器，使用课程提供的 OpenCLIP ViT-B/32 权重进行本地推理。我独立完成了 TODO-07 至 TODO-09 的 11 处填空。

| 练习 | 位置 | 填空数 | 主要计算 |
| --- | --- | ---: | --- |
| TODO-07 | [TextEncoder.__call__](text_encoder.py) | 4 | 12 层因果注意力、首个 EOT 定位、逐行取向量并堆叠、投影 |
| TODO-08 | [CLIP.similarity](clip.py) | 1 | 图像矩阵与转置后的文本矩阵相乘，得到 N × M 个余弦相似度 |
| TODO-09 | [CLIP.contrastive_loss](clip.py) | 6 | 计算相似度和缩放分数，求指数和与逐行交叉熵，再分别对样本和方向取平均 |

[实验报告源码](report/main.tex)为单文件 LaTeX。复制到 Overleaf 的 `main.tex`，选择 XeLaTeX 即可编译。插图由 TikZ 绘制。公开版未填写个人信息。

## 复现课程检查

1. 将课堂发放的 P4 学生包解压，把完整的 `openclip.npz` 和 `demo_data/` 放到本仓库根目录，与 `test.py` 同级。保留其中的 `images/`、`cases.json` 和 `reference.npz`。P1 权重只包含图像分支，不能替代 P4 权重。
2. 在仓库根目录使用 Python 3.9 或更高版本。模型检查仅依赖 NumPy 和 Pillow。本次复测环境为 Windows、Python 3.14.2、NumPy 2.2.6 和 Pillow 12.0.0。
3. 执行以下命令。最后两行分别检索图片和文字。

```shell
python -m pip install "numpy>=1.24" "Pillow>=10"
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

[课程检查脚本](test.py)会重新计算特征并与教师的独立 FP32 参考值比较。实测词元编号完全一致，图像和文本特征的最大绝对误差分别约为 2.76 × 10⁻⁷ 和 2.68 × 10⁻⁷。对称对比损失约为 1.2922 × 10⁻⁵。文搜图和图搜文各通过 5 例，合计 **10/10**。这些精选样例只用于核对实现，不能推算全量数据集准确率。

## 复核报告中的数值

命令行默认只打印最佳图片路径或对应文本。要查看报告中的分数、矩阵和配对顺序对损失的影响，在仓库根目录运行 `python -B` 后粘贴以下代码。交换操作仅作用于内存中的副本。

```python
from test import Test
import numpy as np

t = Test()
m, images, texts = t.model, t.images, t.texts
tokens = m.preprocess_text([r["text"] for r in t.gallery])
print("EOT", (tokens == 49407).argmax(axis=1))
print("stack / concatenate", np.stack(texts[:2]).shape, np.concatenate(texts[:2]).shape)
scores = m.similarity(images, texts)
print("Figure 1", m.similarity(images[:2], texts[:3]))
pairs = np.array([[np.sum(i * x) for x in texts] for i in images])
print("Max difference", np.max(np.abs(scores - pairs)))
print("a panda", [r["score"] for r in t.text_to_image("a panda", 2)])
print("I2T-03", scores[7, 7])
print("Original", m.contrastive_loss(images, texts))
swapped = texts.copy()
swapped[[0, 1]] = texts[[1, 0]]
print("Swapped", m.contrastive_loss(images, swapped))
```

短语 `a panda` 的第一名是 08 号照片，得分约 0.7133。照片与 08 号完整文本的得分约 0.8119。交换前两条文本后，损失升至约 4.7295。不同环境下的浮点结果可能略有差异。

---

## 拾景 · 网页与图库

以下为仓库已有的网页应用。上面的课程检查可以独立运行，无需启动服务。

输入英文描述查找照片，或上传 JPG、PNG、WebP 查找图库已有的描述与标题。模型使用课程微调的 OpenCLIP ViT-B/32 权重，在 CPU 本地推理。可切换全部、课程、自建图库，查看前 3、前 5 或所有匹配。柱状图按图库编号绘制，紫色标出最高分。点开任一照片可直接反向检索。

### 应用目录

```text
python_project_final/
  app.py                 FastAPI 路由、图片读取与 Matplotlib 分数图
  gallery.py             读取记录、构建特征、双向排序
  static/                页面、样式与浏览器交互
  gallery/records.json   自建图库的图片文件名、描述、标题和来源
  image_encoder.py       复用 P1，拆头时按 self.heads 处理 12 或 8 个头
  text_encoder.py        因果注意力和逐样本 EOT 池化
  clip.py                余弦相似度与双向对比损失
  test.py                课程原始检查入口
  openclip.npz           从课程附件复制
  demo_data/             从课程附件复制，保留 images、cases.json、reference.npz
```

### 运行

在含有 app.py 的文件夹打开 PowerShell。首次安装执行以下三行。已有 .venv 可直接使用第二行。
```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```
在 macOS 或 Linux 上，使用对应虚拟环境的 bin/python 替换下列命令的 `& $py`。重开 PowerShell 后再次执行赋值行。

```powershell
& $py -B test.py --check
& $py -B test.py --text "a panda"
& $py -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
& $py -B -m uvicorn app:app --host 127.0.0.1 --port 8000
```

出现 Application startup complete 后，打开 [本地检索页面](http://127.0.0.1:8000/)。Ctrl+C 停止服务。首次启动时计算特征并缓存到 gallery/features.npz。采用单进程，模型在启动时加载一次。文字查询最多 500 个字符，模型按课程预处理截取到 77 个 token。上传文件最大 10 MB、2400 万像素，仅在该次请求中使用。

### 网页演示

- 课程检查先比对独立 FP32 参考特征，再检查损失和两个方向各 5 个案例。本机结果为 10/10，损失约 1.2922 × 10⁻⁵。该结果只反映指定样例。
- 选“课程图库”，输入 a panda，首名应为 #08，约 0.713。点开照片，选择“用这张图搜文字”，首名描述属于 #08，约 0.812。图片查询比较的是包含标题的完整描述。
- 输入 a cat，对比课程图库与全部图库。加入 4 条新记录后，首名从 #08 熊猫（0.597）变为 #11 猫（0.732）。相似度是单位向量的点积。若库中缺少目标，系统仍会返回相对分数最高的条目。
- 课程十条原记录的次序固定。新增记录依次追加，分别保存图片和文字的 512 维单位向量。文搜图取相似度矩阵的唯一一列，图搜文取唯一一行。两者都调用 CLIP.rank 稳定降序排列。

### 扩充自己的图库

把图片放入 gallery 目录，在 gallery/records.json 的数组末尾追加一个对象，例如下方记录。文件路径相对 gallery，采用正斜杠。条目之间用英文逗号分隔，最后一条后面不加逗号。

```json
{"image":"bike.jpg","headline":"A ride by the river","caption":"A red bicycle parked next to a river.","credit":"本人拍摄"}
```

重启服务时自动检查图片内容、文本、顺序、权重和模型代码的变化。可用 `& $py -B gallery.py` 强制重建并检查两组数组形状。一次添加较多图片时，文字每批处理 16 条。保留独立的演示集便于复核课程检查。

### 图片来源与依赖

自建库采用 [scikit-image 0.22.0 的示例图](https://scikit-image.org/docs/stable/api/skimage.data.html)，配有本项目编写的英文描述。Chelsea 由 Stefan van der Walt 提供，coffee 由 Rachel Michetti 提供，camera 由 Lav Varshney 提供，三者为 CC0。astronaut 由 NASA 提供，为公有领域图片。网页运行无需安装 scikit-image。课程代码、权重与十条案例来自 P4 学生包，原图来源记录在 cases.json。

网页原验证环境为 NumPy 2.2.6、Pillow 12.3.0、FastAPI 0.162.5、Uvicorn 0.54.0、python-multipart 0.0.32 和 Matplotlib 3.10.9。

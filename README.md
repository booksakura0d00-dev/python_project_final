# 拾景 — NumPy 图文检索

输入英文描述查找照片，或上传 JPG、PNG、WebP 查找图库已有的描述与标题。模型使用课程微调的 OpenCLIP ViT-B/32 权重，在 CPU 本地推理。可切换全部、课程、自建图库，查看前 3、前 5 或所有匹配。柱状图按图库编号绘制，紫色标出最高分。点开任一照片可直接反向检索。

## 准备课程文件

使用 Python 3.10（本机 3.10.11）。从课程的 project4-学生版.zip 解压 project4-multimodal-student，把其中的 **openclip.npz** 和完整的 **demo_data/** 复制到仓库根目录，和 clip.py 同级。大权重和课程原图由课程附件提供。保留 P4 的完整图文权重。只提供权重时，网页仍可检索自建图库，课程检查需要 demo_data。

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

## 运行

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

## 复现实验

- 课程检查先比对独立 FP32 参考特征，再检查损失和两个方向各 5 个案例。本机结果为 10/10，损失约 1.2922 × 10⁻⁵。该结果只反映指定样例。
- 选“课程图库”，输入 a panda，首名应为 #08，约 0.713。点开照片，选择“用这张图搜文字”，首名描述属于 #08，约 0.812。图片查询比较的是包含标题的完整描述。
- 输入 a cat，对比课程图库与全部图库。加入 4 条新记录后，首名从 #08 熊猫（0.597）变为 #11 猫（0.732）。相似度是单位向量的点积。若库中缺少目标，系统仍会返回相对分数最高的条目。
- 课程十条原记录的次序固定。新增记录依次追加，分别保存图片和文字的 512 维单位向量。文搜图取相似度矩阵的唯一一列，图搜文取唯一一行。两者都调用 CLIP.rank 稳定降序排列。

## 扩充自己的图库

把图片放入 gallery 目录，在 gallery/records.json 的数组末尾追加一个对象，例如下方记录。文件路径相对 gallery，采用正斜杠。条目之间用英文逗号分隔，最后一条后面不加逗号。

```json
{"image":"bike.jpg","headline":"A ride by the river","caption":"A red bicycle parked next to a river.","credit":"本人拍摄"}
```

重启服务时自动检查图片内容、文本、顺序、权重和模型代码的变化。可用 `& $py -B gallery.py` 强制重建并检查两组数组形状。一次添加较多图片时，文字每批处理 16 条。保留独立的演示集便于复核课程检查。

## 图片来源与依赖

自建库采用 [scikit-image 0.22.0 的示例图](https://scikit-image.org/docs/stable/api/skimage.data.html)，配有本项目编写的英文描述。Chelsea 由 Stefan van der Walt 提供，coffee 由 Rachel Michetti 提供，camera 由 Lav Varshney 提供，三者为 CC0。astronaut 由 NASA 提供，为公有领域图片。网页运行无需安装 scikit-image。课程代码、权重与十条案例来自 P4 学生包，原图来源记录在 cases.json。

本地验证环境为 NumPy 2.2.6、Pillow 12.3.0、FastAPI 0.162.5、Uvicorn 0.54.0、python-multipart 0.0.32 和 Matplotlib 3.10.9。

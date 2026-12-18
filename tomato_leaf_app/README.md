# 番茄叶片识别演示

使用 FastAPI、原生 HTML/CSS/JavaScript、PaddlePaddle CPU 和 SQLite。可以上传一张 JPG、PNG 或 WebP 图片，选择实验模型，查看预测类别和模型分数。每次成功预测都会写入 SQLite，并显示在「最近预测」里。

## 本地启动

从 [GitHub 下载 Windows 演示包](https://github.com/babyxxrz/fragrant-stone/releases/download/tomato-leaf-v1.1.0/tomato-leaf-windows.zip)并解压。演示包已包含 ResNet‑18 R2 和 AlexNet A2 权重。

Windows 上双击 `run.cmd`，然后访问 [本地页面](http://127.0.0.1:8000)。首次启动会创建 `.venv` 并联网安装依赖，本项目用 64 位 Python 3.13 验证。演示结束时在启动窗口按 `Ctrl+C`。

也可以在项目目录打开 PowerShell，依次运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## 使用和添加实验权重

当前配置包含 ResNet‑18 R2 和 AlexNet A2。通过 Git 克隆源码时，R2 权重随源码提供。可从演示包提取 `alexnet_A2_best.pdparams` 并放入 `weights/`，然后刷新应用页面。

| 页面选项 | 权重文件 |
|---|---|
| ResNet‑18 · R2 | `weights/resnet18_r2.pdparams` |
| AlexNet · A2 | `weights/alexnet_A2_best.pdparams` |

A2 是搭档提供的 AlexNet 最佳验证权重。该组用 Adam、学习率 `0.0001`、批大小 `32` 训练 5 轮，第 5 轮验证准确率为 `97.86%`。

要增加其他实验，把它的 `.pdparams` 放到 `weights/`，在 `models.json` 的数组里新增一个对象，然后重启服务。下面是 R6 的配置示例：

```json
{
  "id": "resnet18_r6",
  "name": "ResNet-18 · R6（LeakyReLU）",
  "architecture": "resnet18",
  "activation": "leaky_relu",
  "negative_slope": 0.01,
  "weights": "resnet18_r6.pdparams"
}
```

每个 `id` 唯一。`architecture` 选 `resnet18` 或 `alexnet`。标准模型填写 `"activation": "relu"`。`weights` 填写文件名，使用训练时导出的模型权重。五类编号和图片预处理沿用实训项目里的训练配置。

## 文件位置

| 路径 | 用途 |
|---|---|
| `web/` | 上传、模型选择、结果与记录界面 |
| `app.py` | FastAPI 路由 |
| `predictor.py` | 模型构建、权重加载与单图推理 |
| `models.json`、`weights/` | 模型列表和各实验的权重 |
| `data/predictions.sqlite3` | 本地预测记录，服务启动时创建 |

数据库保存图片文件名、模型编号、模型名、类别、分数和预测时间。图片仅在预测请求中读取。更换电脑时可复制 `weights/`，需要保留历史时一并复制 SQLite 文件。

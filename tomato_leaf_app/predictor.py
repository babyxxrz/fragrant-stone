import json
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps, UnidentifiedImageError


CLASS_NAMES = (
    "番茄健康",
    "番茄早疫病",
    "番茄晚疫病",
    "番茄叶霉病",
    "番茄细菌性斑点病",
)
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
logger = logging.getLogger(__name__)


class InvalidImage(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    architecture: str
    activation: str
    weight_path: Path
    negative_slope: float = 0.01


def read_models(config_path: Path, weights_dir: Path) -> dict[str, ModelSpec]:
    records = json.loads(config_path.read_text(encoding="utf-8-sig"))
    models = {}
    for record in records:
        spec = ModelSpec(
            id=record["id"],
            name=record["name"],
            architecture=record["architecture"],
            activation=record.get("activation", "relu"),
            weight_path=weights_dir / record["weights"],
            negative_slope=float(record.get("negative_slope", 0.01)),
        )
        if spec.id in models:
            raise ValueError(f"重复的模型编号 {spec.id}")
        if spec.architecture not in {"resnet18", "alexnet"}:
            raise ValueError(f"{spec.id} 的模型架构不受支持")
        if spec.activation not in {"relu", "leaky_relu"} or (
            spec.activation == "leaky_relu" and spec.architecture != "resnet18"
        ):
            raise ValueError(f"{spec.id} 的激活函数配置不受支持")
        models[spec.id] = spec
    return models


def decode_image(content: bytes) -> Image.Image:
    if not content:
        raise InvalidImage("请选择一张图片。")
    try:
        with Image.open(BytesIO(content)) as source:
            if source.format not in IMAGE_FORMATS:
                raise InvalidImage("请上传 JPG、PNG 或 WebP 格式的图片。")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("图片像素过多，请缩小图片后再上传。")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise InvalidImage("无法读取这张图片，请检查文件是否完整。") from error


class Predictor:
    def __init__(self) -> None:
        self._lock = Lock()
        self._loaded_key = None
        self._model = None
        self._paddle = None
        self._preprocess = None

    def _load_model(self, spec: ModelSpec) -> None:
        import paddle
        from paddle.vision import transforms

        paddle.set_device("cpu")
        # Load before constructing the network so large checkpoints use less peak memory.
        weights = paddle.load(str(spec.weight_path), return_numpy=True)
        constructor = {
            "resnet18": paddle.vision.models.resnet18,
            "alexnet": paddle.vision.models.alexnet,
        }[spec.architecture]
        model = constructor(pretrained=False, num_classes=len(CLASS_NAMES))

        if spec.activation == "leaky_relu":
            model.relu = paddle.nn.LeakyReLU(negative_slope=spec.negative_slope)
            for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
                for block in stage.children():
                    block.relu = paddle.nn.LeakyReLU(negative_slope=spec.negative_slope)

        expected = model.state_dict()
        if not isinstance(weights, dict) or set(weights) != set(expected) or any(
            tuple(weights[name].shape) != tuple(parameter.shape)
            for name, parameter in expected.items()
        ):
            raise ValueError("权重的层名或形状与配置的五分类模型不一致")

        model.set_state_dict(weights)
        model.eval()
        self._paddle = paddle
        self._preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._model = model

    def predict(self, spec: ModelSpec, image: Image.Image) -> tuple[str, float]:
        with self._lock:
            try:
                stat = spec.weight_path.stat()
            except FileNotFoundError as error:
                raise ModelUnavailable(f"请先放入权重文件 {spec.weight_path.name}。") from error

            key = (spec, stat.st_mtime_ns, stat.st_size)
            if key != self._loaded_key:
                self._model = None
                self._loaded_key = None
                try:
                    self._load_model(spec)
                except Exception as error:
                    logger.exception("加载 %s 模型失败", spec.id)
                    raise ModelUnavailable(
                        f"无法加载 {spec.name}。请确认使用的是这个结构的五分类 .pdparams 权重。"
                    ) from error
                self._loaded_key = key

            with self._paddle.no_grad():
                tensor = self._preprocess(image).unsqueeze(0)
                scores = self._paddle.nn.functional.softmax(self._model(tensor), axis=1)
                label_index = int(scores.argmax(axis=1).item())
                return CLASS_NAMES[label_index], float(scores[0, label_index].item())

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import db
from predictor import MAX_IMAGE_BYTES, InvalidImage, ModelUnavailable, Predictor, decode_image, read_models


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"


def create_app(config_path: Path, weights_dir: Path, db_path: Path) -> FastAPI:
    models = read_models(config_path, weights_dir)
    predictor = Predictor()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db.initialize(db_path)
        yield

    application = FastAPI(title="番茄叶片识别", lifespan=lifespan)
    application.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @application.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @application.get("/api/models")
    def get_models():
        return {"models": [
            {
                "id": spec.id,
                "name": spec.name,
                "available": spec.weight_path.is_file(),
                "weights_file": spec.weight_path.name,
            }
            for spec in models.values()
        ]}

    @application.post("/api/predict", status_code=201)
    def predict(image: Annotated[UploadFile, File()], model_id: Annotated[str, Form()]):
        spec = models.get(model_id)
        if spec is None:
            raise HTTPException(404, "请选择列表中的预测模型。")
        if not spec.weight_path.is_file():
            raise HTTPException(503, f"请先放入权重文件 {spec.weight_path.name}。")

        content = image.file.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "图片文件不能超过 10 MB。")

        try:
            with decode_image(content) as decoded:
                label, score = predictor.predict(spec, decoded)
        except InvalidImage as error:
            raise HTTPException(400, str(error)) from error
        except ModelUnavailable as error:
            raise HTTPException(503, str(error)) from error

        image_name = (image.filename or "图片").replace("\\", "/").rsplit("/", 1)[-1]
        return db.save_prediction(db_path, image_name, spec.id, spec.name, label, score)

    @application.get("/api/predictions")
    def get_predictions(limit: Annotated[int, Query(ge=1, le=100)] = 10):
        return {"predictions": db.recent_predictions(db_path, limit)}

    return application


app = create_app(
    config_path=Path(os.getenv("TOMATO_MODEL_CONFIG", BASE_DIR / "models.json")),
    weights_dir=Path(os.getenv("TOMATO_WEIGHTS_DIR", BASE_DIR / "weights")),
    db_path=Path(os.getenv("TOMATO_DB_PATH", BASE_DIR / "data" / "predictions.sqlite3")),
)

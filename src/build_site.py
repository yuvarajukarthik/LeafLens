"""Build the free online version of LeafLens, which runs inside the browser.

    pip install tf2onnx onnx
    python -m src.build_site            # writes the website to site/

Both models are converted to ONNX. Each one returns the species scores and a
heatmap for every species. The page is the normal one from static/, except that
js/api.js (which talks to the Python server) is replaced by js/api.browser.js.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from src.config import PROJECT_ROOT, get_config, get_paths
from src.data.plant_info import get_info, load_plant_info
from src.models.predictor import KerasPredictor, YoloPredictor, read_class_names

SITE = PROJECT_ROOT / "site"
STATIC = PROJECT_ROOT / "static"

# Libraries the browser needs: ONNX Runtime runs the models, heic-to reads iPhone photos.
CDN = "https://cdn.jsdelivr.net/npm"
LIBRARIES = [
    f"{CDN}/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs",
    f"{CDN}/onnxruntime-web@1.20.1/dist/ort-wasm-simd-threaded.mjs",
    f"{CDN}/onnxruntime-web@1.20.1/dist/ort-wasm-simd-threaded.wasm",
    f"{CDN}/heic-to@1.6.7/dist/heic-to.min.js",
]


def convert_keras(predictor: KerasPredictor, target: Path) -> None:
    """Input: 1 x 224 x 224 x 3 RGB, 0..1. Outputs: scores, heat (rows, cols, species)."""
    import keras
    import tensorflow as tf
    import tf2onnx
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    base = next(layer for layer in predictor.model.layers if isinstance(layer, keras.Model))
    last_map = next(layer for layer in reversed(base.layers) if len(layer.output.shape) == 4)
    features = keras.Model(base.input, last_map.output)
    weights, bias = predictor.model.get_layer("species").get_weights()

    def run(image):
        maps = features(image * 255.0, training=False)
        logits = tf.linalg.matmul(tf.reduce_mean(maps, axis=[1, 2]), weights) + bias
        heat = tf.tensordot(maps, weights, axes=1)
        return tf.nn.softmax(logits, name="scores"), tf.identity(heat, name="heat")

    spec = tf.TensorSpec([1, predictor.size, predictor.size, 3], tf.float32, name="image")
    frozen = convert_variables_to_constants_v2(tf.function(run).get_concrete_function(spec))
    tf2onnx.convert.from_graph_def(frozen.graph.as_graph_def(), input_names=["image:0"],
                                   output_names=["scores:0", "heat:0"], opset=15, output_path=str(target))


def convert_yolo(predictor: YoloPredictor, target: Path) -> None:
    """Input: 1 x 3 x 320 x 320 RGB, 0..1. Outputs: scores, heat (species, rows, cols)."""
    import numpy as np
    import torch

    network = predictor.model.model.float().eval()
    order = [int(np.flatnonzero(predictor.mapping == i)[0]) for i in range(len(predictor.class_names))]

    class ScoresAndHeat(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body, self.head = network.model[:-1], network.model[-1]

        def forward(self, image):
            maps = self.head.conv(self.body(image))
            logits = self.head.linear(maps.mean(dim=(2, 3)))
            heat = torch.einsum("bchw,sc->bshw", maps, self.head.linear.weight)
            return logits.softmax(1)[:, order], heat[:, order]

    blank = torch.zeros(1, 3, predictor.size, predictor.size)
    torch.onnx.export(ScoresAndHeat().eval(), blank, str(target), opset_version=15,
                      input_names=["image"], output_names=["scores", "heat"])


def write_data(class_names: list[str]) -> None:
    """Everything the Python server would answer, as ready-made JSON files."""
    config, paths = get_config(), get_paths()
    info = load_plant_info(paths.plant_info)
    species = []
    for label in class_names:
        entry = get_info(info, label)
        species.append({"label": label, "display_name": entry["display_name"], "info": entry})
    settings = {key: config["api"][key] for key in ("confidence_threshold", "min_image_detail", "top_k")}
    data = SITE / "data"
    data.mkdir()
    (data / "classes.json").write_text(json.dumps(
        {"count": len(species), "demo": False, "settings": settings, "species": species}, ensure_ascii=False))
    metrics = json.loads((paths.reports_dir / "metrics.json").read_text(encoding="utf-8"))
    (data / "metrics.json").write_text(json.dumps({**metrics, "available": True}))
    (SITE / "reports").mkdir()
    for image in metrics.get("images", []):
        shutil.copy(paths.reports_dir / image, SITE / "reports" / image)


def write_page() -> None:
    """Copy the page, swap the server connection for the browser one, add the libraries."""
    shutil.copytree(STATIC, SITE, dirs_exist_ok=True)
    (SITE / "js" / "api.browser.js").replace(SITE / "js" / "api.js")
    page = SITE / "index.html"
    html = page.read_text(encoding="utf-8")
    page.write_text(html.replace("Runs on an ordinary laptop CPU", "Your photos stay on your device"), encoding="utf-8")
    (SITE / ".nojekyll").touch()  # GitHub Pages: publish the files as they are
    (SITE / "vendor").mkdir()
    for url in LIBRARIES:
        urllib.request.urlretrieve(url, SITE / "vendor" / url.rsplit("/", 1)[1])


def main() -> None:
    config, paths = get_config(), get_paths()
    labels = read_class_names(paths.model_class_names)
    for old in SITE.glob("*"):  # keeps the hidden .git file, if there is one
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    write_page()
    (SITE / "models").mkdir()
    sizes = config["preprocess"]
    convert_yolo(YoloPredictor(paths.models_dir / "yolo_best.pt", labels, sizes["yolo_size"]), SITE / "models" / "yolo.onnx")
    convert_keras(KerasPredictor(paths.models_dir / "keras_best.keras", labels, sizes["keras_size"]), SITE / "models" / "keras.onnx")
    write_data(labels)
    print(f"Website written to {SITE}")


if __name__ == "__main__":
    main()

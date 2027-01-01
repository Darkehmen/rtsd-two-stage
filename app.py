import argparse
import importlib.util
import json
import os
import pathlib
import threading
import time
import uuid

import cv2
import gradio as gr
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PACKAGE = HERE.parent / "rtsd_pipeline_v2_onnx_checked"
COLUMNS = ["id", "class", "det_conf", "cls_conf", "x1", "y1", "x2", "y2"]
MAX_PIXELS = 20_000_000


def load_pipeline(folder):
    folder = pathlib.Path(folder).expanduser().resolve()
    for name in ("config.json", "predict.py", "detector.onnx", "classifier.onnx"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Не найден {folder / name}")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not cfg.get("onnx", {}).get("validation_passed", False):
        raise ValueError("Нужен проверенный пакет: onnx.validation_passed должен быть true.")
    spec = importlib.util.spec_from_file_location("rtsd_predict_" + uuid.uuid4().hex, folder / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RTSDPipeline(folder), cfg


def annotate(rgb, predictions):
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = canvas.shape[:2]
    thickness = max(1, round(max(height, width) / 800))
    font_scale = max(0.45, min(1.0, max(height, width) / 1800))
    for i, d in enumerate(predictions, 1):
        coords = d["box"]
        x1, y1, x2, y2 = [int(round(float(x))) for x in coords]
        x1, x2 = np.clip([x1, x2], 0, width - 1).tolist()
        y1, y2 = np.clip([y1, y2], 0, height - 1).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 200, 60), thickness)
        label = f"{i}: {d['class']} | cls {d['cls_conf']:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = max(0, min(x1, width - tw - 5))
        ty = max(th + 3, min(height - base - 2, y1 - 5))
        cv2.rectangle(canvas, (tx, max(0, ty-th-3)),
                      (min(width-1, tx+tw+4), min(height-1, ty+base+2)), (25,25,25), -1)
        cv2.putText(canvas, label, (tx+2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255,255,255), thickness, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def make_handler(pipe):
    lock = threading.Lock()

    def run(rgb):
        if rgb is None:
            raise gr.Error("Сначала загрузите изображение.")
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise gr.Error("Ожидается RGB-изображение uint8.")
        if rgb.shape[0] * rgb.shape[1] > MAX_PIXELS:
            raise gr.Error("Изображение больше 20 Мп. Уменьшите его перед загрузкой.")
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        with lock:
            start = time.perf_counter()
            predictions = pipe.predict(bgr)
            elapsed = time.perf_counter() - start
        rows = []
        for i, d in enumerate(predictions, 1):
            rows.append([i, d["class"], d["det_conf"], d["cls_conf"], *d["box"]])
        table = pd.DataFrame(rows, columns=COLUMNS)
        status = (f"Найдено знаков: {len(predictions)}. Время пайплайна: {elapsed:.2f} с. "
                  "Первый запрос включает инициализацию runtime; это не бенчмарк.")
        if not predictions:
            status += " Пустой результат не гарантирует, что на фото нет знаков."
        return annotate(rgb, predictions), table, predictions, status

    return run


def create_demo(package=DEFAULT_PACKAGE):
    pipe, cfg = load_pipeline(package)
    run = make_handler(pipe)
    with gr.Blocks(title="RTSD — распознавание дорожных знаков") as demo:
        gr.Markdown("# RTSD: детекция и классификация дорожных знаков\n"
                    "Двухэтапный пайплайн: детектор → кроп → классификатор на 105 классов. "
                    "ONNX FP32, CPU. Загрузите фото и нажмите «Распознать».")
        gr.Markdown(f"Порог детектора: `{cfg['conf']}` · размер детектора: `{cfg['det_imgsz']}` · "
                    f"размер классификатора: `{cfg['cls_imgsz']}`. Настройки проверенного пакета не меняются.")
        with gr.Row():
            inp = gr.Image(type="numpy", image_mode="RGB", sources=["upload"], label="Исходное изображение")
            output = gr.Image(type="numpy", image_mode="RGB", label="Результат", interactive=False)
        with gr.Row():
            submit = gr.Button("Распознать", variant="primary")
            clear = gr.Button("Очистить")
        status = gr.Textbox(label="Статус", interactive=False)
        table = gr.Dataframe(headers=COLUMNS, value=pd.DataFrame(columns=COLUMNS),
                             interactive=False, label="Найденные знаки")
        with gr.Accordion("JSON", open=False):
            raw = gr.JSON(value=[], label="Ответ RTSDPipeline")
        with gr.Accordion("Как читать результат и ограничения", open=False):
            gr.Markdown("Класс показывается идентификатором RTSD, например `5_19_1`. "
                        "`det_conf` — оценка детектора, `cls_conf` — оценка классификатора. "
                        "Это не гарантированные вероятности правильного ответа; мы не перемножаем их.\n\n"
                        "Известные ограничения: мелкие знаки пропускаются чаще, похожие классы могут путаться. "
                        "Модель выбирает один из 105 классов, а не проверяет все возможные знаки. "
                        "Это портфолио-демо, не система для принятия решений при вождении.\n\n"
                        "Совпадение ONNX с PT проверялось на 300 кропах и 50 кадрах; "
                        "полные ONNX-метрики val отдельно не измерены. Загружайте только изображения, "
                        "которые готовы передать на сервер этого демо.")
        submit.click(run, inputs=inp, outputs=[output, table, raw, status],
                     concurrency_limit=1, concurrency_id="rtsd_inference", api_name=False)
        clear.click(lambda: (None, None, pd.DataFrame(columns=COLUMNS), [], ""),
                    outputs=[inp, output, table, raw, status], queue=False, api_name=False)
    demo.queue(max_size=8, default_concurrency_limit=1)
    return demo, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=pathlib.Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--share", action="store_true", help="Создать публичный туннель с паролем")
    args = parser.parse_args()
    auth = None
    if args.share:
        password = os.environ.get("RTSD_DEMO_PASSWORD", "")
        if len(password) < 12:
            parser.error("Для --share задайте RTSD_DEMO_PASSWORD длиной от 12 символов.")
        auth = ("rtsd", password)
    demo, _ = create_demo(args.package)
    demo.launch(share=args.share, auth=auth, server_name="127.0.0.1", show_error=False)

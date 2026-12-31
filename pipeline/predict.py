import json
import pathlib
import cv2
from ultralytics import YOLO

HERE = pathlib.Path(__file__).resolve().parent

class RTSDPipeline:
    def __init__(self, folder=HERE):
        folder = pathlib.Path(folder)
        self.cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        self.det = YOLO(str(folder / self.cfg['detector_file']), task='detect')
        self.cls = YOLO(str(folder / self.cfg['classifier_file']), task='classify')

    def predict(self, image):
        if isinstance(image, (str, pathlib.Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise FileNotFoundError(image)
        else:
            img = image
        c = self.cfg
        H, W = img.shape[:2]
        result = self.det.predict(img, imgsz=c['det_imgsz'], conf=c['conf'],
                                  rect=True, device='cpu', verbose=False)[0]
        out = []
        for b in result.boxes:
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            w,h = x2-x1,y2-y1
            crop = img[int(max(0,y1-h*c['pad']/2)):int(min(H,y2+h*c['pad']/2)),
                       int(max(0,x1-w*c['pad']/2)):int(min(W,x2+w*c['pad']/2))]
            if crop.size == 0:
                continue
            r = self.cls.predict(crop, imgsz=c['cls_imgsz'], device='cpu', verbose=False)[0]
            out.append({'box':[round(v,1) for v in (x1,y1,x2,y2)],
                        'class':r.names[r.probs.top1],
                        'det_conf':round(float(b.conf),4),
                        'cls_conf':round(float(r.probs.top1conf),4)})
        return out

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    print(json.dumps(RTSDPipeline().predict(ap.parse_args().image),ensure_ascii=False,indent=2))

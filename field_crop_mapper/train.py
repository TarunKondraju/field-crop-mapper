"""Train the crop model on the tiles made by train_build. Run: python -m field_crop_mapper.train [epochs] [batch]"""
import os, sys, shutil
from . import config


def main():
    from ultralytics import YOLO
    import torch
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    data = os.path.join(config.WORK, 'train', 'data.yaml')
    if not os.path.exists(data):
        raise SystemExit('Build the training tiles first: python -m field_crop_mapper.train_build')
    model = YOLO('yolo26s-sem.yaml').load('yolo26s-seg.pt')      # starting weights are downloaded by ultralytics
    model.train(data=data, epochs=epochs, imgsz=512, batch=batch, device=0 if torch.cuda.is_available() else 'cpu',
                workers=0, amp=False, project=os.path.join(config.WORK, 'train', 'runs'), name='crop', exist_ok=True,
                plots=False, patience=epochs, seed=0, flipud=0.5, fliplr=0.5, degrees=90, scale=0.3, mosaic=0.5,
                close_mosaic=5, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4)
    os.makedirs(os.path.dirname(config.WEIGHTS), exist_ok=True)
    shutil.copy2(os.path.join(config.WORK, 'train', 'runs', 'crop', 'weights', 'best.pt'), config.WEIGHTS)
    print('Model saved to', config.WEIGHTS)


if __name__ == '__main__':
    main()

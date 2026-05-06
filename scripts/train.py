from ultralytics import YOLO

from src.dataset import fix_paths_in_txt, create_yaml_file

def train(model):
    results = model.train(
        data="/kaggle/working/plane_detection.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        patience=5,
        optimizer='AdamW',
        lr0=0.01,
        verbose=True,
        project='/kaggle/working/runs',
        name='plane_detection',
        device=0
    )

    metrics = results.results_dict
    map50 = metrics.get('metrics/mAP50(B)', 0)

    print(f"mAP50:{map50:.4f}")

    best_weights = '/kaggle/working/runs/detect/plane_detection/weights/best.pt'
    last_weights = '/kaggle/working/runs/detect/plane_detection/weights/last.pt'


def main():

    dataset_path = '/kaggle/input/datasets/verrronikka/my-hrplanes/'
    train_count = fix_paths_in_txt(
        f'{dataset_path}/train.txt',
        '/kaggle/working/train.txt',
        dataset_path,
    )

    create_yaml_file()

    model = YOLO("yolov8n.pt") 
    train(model)


if __name__ == "__main__":
    main()
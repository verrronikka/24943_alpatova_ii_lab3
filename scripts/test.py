from ultralytics import YOLO

from src.dataset import fix_paths_in_txt, create_yaml_file


def test(model):
    results = model.val(
        data='/kaggle/working/plane_detection.yaml',
        split='test',
        imgsz=640,
        batch=16,
        device=0
    )

    print(f"\n📊 ТЕСТОВЫЕ МЕТРИКИ:")
    print(f"mAP50:     {results.box.map50:.4f}")
    print(f"mAP50-95:  {results.box.map:.4f}")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall:    {results.box.mr:.4f}")


def main():

    dataset_path = '/kaggle/input/datasets/verrronikka/my-hrplanes/'
    test_count = fix_paths_in_txt(
        f'{dataset_path}/test.txt',
        '/kaggle/working/test.txt',
        dataset_path,
    )

    create_yaml_file()

    model = YOLO('/kaggle/working/runs/plane_detection/weights/best.pt')

    test(model)


if __name__ == "__main__":
    main()
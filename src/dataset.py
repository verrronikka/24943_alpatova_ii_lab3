import os
import yaml


def create_yaml_file():
    yolo_yaml = {
        'train': '/kaggle/working/train.txt',
        'val': '/kaggle/working/validation.txt',
        'test': '/kaggle/working/test.txt',
        'nc': 1,
        'names': ['Plane']
    }
    with open('/kaggle/working/plane_detection.yaml', 'w') as f:
        yaml.dump(yolo_yaml, f, default_flow_style=False, sort_keys=False)


def fix_paths_in_txt(input_txt, output_txt, dataset_root):
    with open(input_txt, 'r') as f:
        lines = f.readlines()

    corrected_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        filename = os.path.basename(line)

        correct_path = os.path.join(dataset_root, 'img', filename)

        corrected_lines.append(correct_path)

    with open(output_txt, 'w') as f:
        f.write('\n'.join(corrected_lines))

    return len(corrected_lines)

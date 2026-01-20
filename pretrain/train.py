import os
import json
import torch
import torch.utils.data
import cv2
import numpy as np
from PIL import Image
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
# torchvision.transforms は画像単体用なので、物体検出用にラップして使います
import torchvision.transforms as T
import random

# ---------------------------------------------------------
# 1. クラス定義とIDのマッピング (変更なし)
# ---------------------------------------------------------
CLASS_DEFINITIONS = [
    {"name": "background", "train_dataset_name": "__background__"},
    {"name": "cracker_box", "train_dataset_name": "Cheez-it cracker box"},
    {"name": "sugar_box", "train_dataset_name": "Domino sugar box"},
    {"name": "pudding_box", "train_dataset_name": "Jell-o chocolate pudding box"},
    {"name": "gelatin_box", "train_dataset_name": "Jell-o strawberry gelatin box"},
    {"name": "potted_meat_can", "train_dataset_name": "Spam potted meat can"},
    {"name": "master_chef_can", "train_dataset_name": "Master chef coffee can"},
    {"name": "tuna_fish_can", "train_dataset_name": "Starkist tuna fish can"},
    {"name": "chips_can", "train_dataset_name": "Pringles chips can"},
    {"name": "mustard_bottle", "train_dataset_name": "Frenchs mustard bottle"},
    {"name": "tomato_soup_can", "train_dataset_name": "Tomato soup can"},
    {"name": "banana", "train_dataset_name": "Plastic banana"},
    {"name": "strawberry", "train_dataset_name": "Plastic strawberry"},
    {"name": "apple", "train_dataset_name": "Plastic apple"},
    {"name": "lemon", "train_dataset_name": "Plastic lemon"},
    {"name": "peach", "train_dataset_name": "Plastic peach"},
    {"name": "pear", "train_dataset_name": "Plastic pear"},
    {"name": "orange", "train_dataset_name": "Plastic orange"},
    {"name": "plum", "train_dataset_name": "Plastic plum"},
    {"name": "windex_bottle", "train_dataset_name": "Windex Spray bottle"},
    {"name": "bleach_cleanser", "train_dataset_name": "Srub cleanser bottle"},
    {"name": "sponge", "train_dataset_name": "Scotch brite dobie sponge"},
    {"name": "pitcher_base", "train_dataset_name": "Pitcher base"},
    {"name": "pitcher_lid", "train_dataset_name": "Pitcher lid"},
    {"name": "plate", "train_dataset_name": "Plate"},
    {"name": "bowl", "train_dataset_name": "Bowl"},
    {"name": "fork", "train_dataset_name": "Fork"},
    {"name": "spoon", "train_dataset_name": "Spoon"},
    {"name": "spatula", "train_dataset_name": "Spatula"},
    {"name": "wine_glass", "train_dataset_name": "Wine glass"},
    {"name": "mug", "train_dataset_name": "Mug"},
    {"name": "large_marker", "train_dataset_name": "Large marker"},
    {"name": "small_marker", "train_dataset_name": "Small marker"},
    {"name": "padlock", "train_dataset_name": "Keys (from the Padlock)"},
    {"name": "bolt_and_nut", "train_dataset_name": "Bolt and nut"},
    {"name": "clamp", "train_dataset_name": "Clamps"},
    {"name": "credit_card_blank", "train_dataset_name": "Credit card blank"},
    {"name": "mini_soccer_ball", "train_dataset_name": "Mini soccer ball"},
    {"name": "softball", "train_dataset_name": "Soft ball"},
    {"name": "baseball", "train_dataset_name": "Baseball"},
    {"name": "tennis_ball", "train_dataset_name": "Tennis ball"},
    {"name": "racquetball", "train_dataset_name": "Racquetball"},
    {"name": "golf_ball", "train_dataset_name": "Golf ball"},
    {"name": "marble", "train_dataset_name": "Marbles"},
    {"name": "cup", "train_dataset_name": "Cups"},
    {"name": "foam_brick", "train_dataset_name": "Foam brick"},
    {"name": "dice", "train_dataset_name": "Dice"},
    {"name": "rope", "train_dataset_name": "Rope"},
    {"name": "chain", "train_dataset_name": "Chain"},
    {"name": "rubiks_cube", "train_dataset_name": "Rubiks cube"},
    {"name": "colored_wood_block", "train_dataset_name": "Colored wood blocks"},
    {"name": "nine_hole_peg_test", "train_dataset_name": "9-peg-hole test"},
    {"name": "toy_airplane", "train_dataset_name": "Toy airplane"},
    {"name": "lego_duplo", "train_dataset_name": "Lego duplo"},
    {"name": "magazine", "train_dataset_name": "Magazine"},
    {"name": "black_t_shirt", "train_dataset_name": "Black t-shirt"},
    {"name": "timer", "train_dataset_name": "Timer"},
    {"name": "unknown", "train_dataset_name": "Unknown"},
    {"name": "object", "train_dataset_name": "object"}
]

NAME_TO_ID = {item["train_dataset_name"]: i for i, item in enumerate(CLASS_DEFINITIONS)}

# ---------------------------------------------------------
# データ拡張用のカスタムTransforms (変更なし)
# ---------------------------------------------------------
class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

class ToTensor(object):
    def __call__(self, image, target):
        image = T.functional.to_tensor(image)
        return image, target

class RandomHorizontalFlip(object):
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            height, width = image.size
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            bbox = target["boxes"]
            bbox[:, [0, 2]] = width - bbox[:, [2, 0]]
            target["boxes"] = bbox
        return image, target

class ColorJitter(object):
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        self.jitter = T.ColorJitter(brightness, contrast, saturation, hue)

    def __call__(self, image, target):
        image = self.jitter(image)
        return image, target

def get_transform(train):
    transforms = []
    if train:
        transforms.append(ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
        transforms.append(RandomHorizontalFlip(0.5))
    transforms.append(ToTensor())
    return Compose(transforms)


# ---------------------------------------------------------
# 2. Datasetクラス (変更なし)
# ---------------------------------------------------------
class WRSDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms
        self.imgs = []
        if os.path.exists(root_dir):
            all_files = sorted(os.listdir(root_dir))
            for f in all_files:
                if f.endswith(".png"):
                    json_name = f.replace(".png", ".json")
                    if json_name in all_files:
                        self.imgs.append(f)
        else:
            print(f"Warning: Directory not found: {root_dir}")

    def __getitem__(self, idx):
        img_filename = self.imgs[idx]
        json_filename = img_filename.replace(".png", ".json")
        
        img_path = os.path.join(self.root_dir, img_filename)
        json_path = os.path.join(self.root_dir, json_filename)

        img = Image.open(img_path).convert("RGB")
        
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        boxes = []
        labels = []
        
        for shape in data['shapes']:
            label_name = shape['label']
            if shape['shape_type'] == 'rectangle':
                points = shape['points']
                x1 = min(points[0][0], points[1][0])
                y1 = min(points[0][1], points[1][1])
                x2 = max(points[0][0], points[1][0])
                y2 = max(points[0][1], points[1][1])
                
                if label_name in NAME_TO_ID:
                    label_id = NAME_TO_ID[label_name]
                    boxes.append([x1, y1, x2, y2])
                    labels.append(label_id)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        image_id = torch.tensor([idx])
        
        if len(boxes) > 0:
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
        else:
            area = torch.as_tensor([], dtype=torch.float32)
            iscrowd = torch.as_tensor([], dtype=torch.int64)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.as_tensor([], dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.imgs)

# ---------------------------------------------------------
# 3. モデル取得関数 (指定された重みをロード)
# ---------------------------------------------------------
def get_model_instance_segmentation(num_classes, weights_path):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    
    if os.path.exists(weights_path):
        print(f"Loading weights from {weights_path}...")
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        try:
            state_dict = torch.load(weights_path, map_location=device)
            new_state_dict = {}
            
            for k, v in state_dict.items():
                # キーの変換処理
                if "backbone.fpn.inner_blocks" in k or "backbone.fpn.layer_blocks" in k:
                    parts = k.split('.')
                    if len(parts) >= 5 and parts[4] == '0':
                        new_key = ".".join(parts[:4] + parts[5:])
                        new_state_dict[new_key] = v
                    else:
                        new_state_dict[k] = v
                
                elif "rpn.head.conv.0.0" in k:
                    new_key = k.replace("rpn.head.conv.0.0", "rpn.head.conv")
                    new_state_dict[new_key] = v
                
                elif "roi_heads.box_predictor" in k:
                    continue
                else:
                    new_state_dict[k] = v

            model.load_state_dict(new_state_dict, strict=False)
            print("Successfully loaded backbone/RPN weights.")
            
        except Exception as e:
            print(f"Error loading custom weights: {e}")
            print("Using random initialization instead (except for standard layers).")
    else:
        print(f"Warning: Weights file {weights_path} not found. Using random initialization.")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

# ---------------------------------------------------------
# 4. 学習実行
# ---------------------------------------------------------
def main():
    NUM_CLASSES = len(CLASS_DEFINITIONS)
    BATCH_SIZE = 4
    NUM_EPOCHS = 10
    
    # ---------------------------------------------------------
    # 変更点: Adam用の学習率設定 (SGDより小さくするのが一般的)
    # ---------------------------------------------------------
    LEARNING_RATE = 0.0001 
    
    PRETRAINED_WEIGHTS_PATH = "id9_model_e50.pth"

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    # Transform
    data_transform = get_transform(train=True)
    
    # Datasetの準備
    datasets = []
    base_dir_b = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/b"
    for i in range(1, 5): 
        dir_path = os.path.join(base_dir_b, f"seed{i}")
        ds = WRSDataset(dir_path, transforms=data_transform)
        if len(ds) > 0:
            datasets.append(ds)

    base_dir_c = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/c"
    for i in range(5, 21):
        dir_path = os.path.join(base_dir_c, f"seed{i}")
        ds = WRSDataset(dir_path, transforms=data_transform)
        if len(ds) > 0:
            datasets.append(ds)

    if not datasets:
        print("Error: No datasets found.")
        return

    full_dataset = torch.utils.data.ConcatDataset(datasets)
    print(f"Total images for training: {len(full_dataset)}")

    def collate_fn(batch):
        return tuple(zip(*batch))

    data_loader = torch.utils.data.DataLoader(
        full_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=0,
        collate_fn=collate_fn
    )

    # モデルの初期化
    model = get_model_instance_segmentation(NUM_CLASSES, PRETRAINED_WEIGHTS_PATH)
    model.to(device)

    # ---------------------------------------------------------
    # 変更点: OptimizerをAdamに変更
    # ---------------------------------------------------------
    params = [p for p in model.parameters() if p.requires_grad]
    
    # Adam Optimizerの使用
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE, weight_decay=0.0005)
    
    # スケジューラもAdamのLRに合わせて調整 (必要に応じて)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)

    print("Start training with Custom Pretrained Weights, Data Augmentation, and Adam Optimizer...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        
        for i, (images, targets) in enumerate(data_loader):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            
            if i % 50 == 0:
                print(f"Epoch: {epoch+1}, Iter: {i}, Loss: {losses.item():.4f}")

        lr_scheduler.step()
        print(f"Epoch {epoch+1} finished. Average Loss: {epoch_loss / len(data_loader):.4f}")

    torch.save(model.state_dict(), "finetuned_model_augmented_custom_adam.pth")
    print("Model saved to finetuned_model_augmented_custom_adam.pth")

if __name__ == "__main__":
    main()





# import os
# import json
# import torch
# import torch.utils.data
# import cv2
# import numpy as np
# from PIL import Image
# import torchvision
# from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
# # torchvision.transforms は画像単体用なので、物体検出用にラップして使います
# import torchvision.transforms as T
# import random

# # ---------------------------------------------------------
# # 1. クラス定義とIDのマッピング (変更なし)
# # ---------------------------------------------------------
# CLASS_DEFINITIONS = [
#     {"name": "background", "train_dataset_name": "__background__"},
#     {"name": "cracker_box", "train_dataset_name": "Cheez-it cracker box"},
#     {"name": "sugar_box", "train_dataset_name": "Domino sugar box"},
#     {"name": "pudding_box", "train_dataset_name": "Jell-o chocolate pudding box"},
#     {"name": "gelatin_box", "train_dataset_name": "Jell-o strawberry gelatin box"},
#     {"name": "potted_meat_can", "train_dataset_name": "Spam potted meat can"},
#     {"name": "master_chef_can", "train_dataset_name": "Master chef coffee can"},
#     {"name": "tuna_fish_can", "train_dataset_name": "Starkist tuna fish can"},
#     {"name": "chips_can", "train_dataset_name": "Pringles chips can"},
#     {"name": "mustard_bottle", "train_dataset_name": "Frenchs mustard bottle"},
#     {"name": "tomato_soup_can", "train_dataset_name": "Tomato soup can"},
#     {"name": "banana", "train_dataset_name": "Plastic banana"},
#     {"name": "strawberry", "train_dataset_name": "Plastic strawberry"},
#     {"name": "apple", "train_dataset_name": "Plastic apple"},
#     {"name": "lemon", "train_dataset_name": "Plastic lemon"},
#     {"name": "peach", "train_dataset_name": "Plastic peach"},
#     {"name": "pear", "train_dataset_name": "Plastic pear"},
#     {"name": "orange", "train_dataset_name": "Plastic orange"},
#     {"name": "plum", "train_dataset_name": "Plastic plum"},
#     {"name": "windex_bottle", "train_dataset_name": "Windex Spray bottle"},
#     {"name": "bleach_cleanser", "train_dataset_name": "Srub cleanser bottle"},
#     {"name": "sponge", "train_dataset_name": "Scotch brite dobie sponge"},
#     {"name": "pitcher_base", "train_dataset_name": "Pitcher base"},
#     {"name": "pitcher_lid", "train_dataset_name": "Pitcher lid"},
#     {"name": "plate", "train_dataset_name": "Plate"},
#     {"name": "bowl", "train_dataset_name": "Bowl"},
#     {"name": "fork", "train_dataset_name": "Fork"},
#     {"name": "spoon", "train_dataset_name": "Spoon"},
#     {"name": "spatula", "train_dataset_name": "Spatula"},
#     {"name": "wine_glass", "train_dataset_name": "Wine glass"},
#     {"name": "mug", "train_dataset_name": "Mug"},
#     {"name": "large_marker", "train_dataset_name": "Large marker"},
#     {"name": "small_marker", "train_dataset_name": "Small marker"},
#     {"name": "padlock", "train_dataset_name": "Keys (from the Padlock)"},
#     {"name": "bolt_and_nut", "train_dataset_name": "Bolt and nut"},
#     {"name": "clamp", "train_dataset_name": "Clamps"},
#     {"name": "credit_card_blank", "train_dataset_name": "Credit card blank"},
#     {"name": "mini_soccer_ball", "train_dataset_name": "Mini soccer ball"},
#     {"name": "softball", "train_dataset_name": "Soft ball"},
#     {"name": "baseball", "train_dataset_name": "Baseball"},
#     {"name": "tennis_ball", "train_dataset_name": "Tennis ball"},
#     {"name": "racquetball", "train_dataset_name": "Racquetball"},
#     {"name": "golf_ball", "train_dataset_name": "Golf ball"},
#     {"name": "marble", "train_dataset_name": "Marbles"},
#     {"name": "cup", "train_dataset_name": "Cups"},
#     {"name": "foam_brick", "train_dataset_name": "Foam brick"},
#     {"name": "dice", "train_dataset_name": "Dice"},
#     {"name": "rope", "train_dataset_name": "Rope"},
#     {"name": "chain", "train_dataset_name": "Chain"},
#     {"name": "rubiks_cube", "train_dataset_name": "Rubiks cube"},
#     {"name": "colored_wood_block", "train_dataset_name": "Colored wood blocks"},
#     {"name": "nine_hole_peg_test", "train_dataset_name": "9-peg-hole test"},
#     {"name": "toy_airplane", "train_dataset_name": "Toy airplane"},
#     {"name": "lego_duplo", "train_dataset_name": "Lego duplo"},
#     {"name": "magazine", "train_dataset_name": "Magazine"},
#     {"name": "black_t_shirt", "train_dataset_name": "Black t-shirt"},
#     {"name": "timer", "train_dataset_name": "Timer"},
#     {"name": "unknown", "train_dataset_name": "Unknown"},
#     {"name": "object", "train_dataset_name": "object"}
# ]

# NAME_TO_ID = {item["train_dataset_name"]: i for i, item in enumerate(CLASS_DEFINITIONS)}

# # ---------------------------------------------------------
# # データ拡張用のカスタムTransforms (変更なし)
# # ---------------------------------------------------------
# class Compose(object):
#     def __init__(self, transforms):
#         self.transforms = transforms

#     def __call__(self, image, target):
#         for t in self.transforms:
#             image, target = t(image, target)
#         return image, target

# class ToTensor(object):
#     def __call__(self, image, target):
#         image = T.functional.to_tensor(image)
#         return image, target

# class RandomHorizontalFlip(object):
#     def __init__(self, prob=0.5):
#         self.prob = prob

#     def __call__(self, image, target):
#         if random.random() < self.prob:
#             height, width = image.size
#             image = image.transpose(Image.FLIP_LEFT_RIGHT)
#             bbox = target["boxes"]
#             bbox[:, [0, 2]] = width - bbox[:, [2, 0]]
#             target["boxes"] = bbox
#         return image, target

# class ColorJitter(object):
#     def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
#         self.jitter = T.ColorJitter(brightness, contrast, saturation, hue)

#     def __call__(self, image, target):
#         image = self.jitter(image)
#         return image, target

# def get_transform(train):
#     transforms = []
#     if train:
#         transforms.append(ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
#         transforms.append(RandomHorizontalFlip(0.5))
#     transforms.append(ToTensor())
#     return Compose(transforms)


# # ---------------------------------------------------------
# # 2. Datasetクラス (変更なし)
# # ---------------------------------------------------------
# class WRSDataset(torch.utils.data.Dataset):
#     def __init__(self, root_dir, transforms=None):
#         self.root_dir = root_dir
#         self.transforms = transforms
#         self.imgs = []
#         if os.path.exists(root_dir):
#             all_files = sorted(os.listdir(root_dir))
#             for f in all_files:
#                 if f.endswith(".png"):
#                     json_name = f.replace(".png", ".json")
#                     if json_name in all_files:
#                         self.imgs.append(f)
#         else:
#             print(f"Warning: Directory not found: {root_dir}")

#     def __getitem__(self, idx):
#         img_filename = self.imgs[idx]
#         json_filename = img_filename.replace(".png", ".json")
        
#         img_path = os.path.join(self.root_dir, img_filename)
#         json_path = os.path.join(self.root_dir, json_filename)

#         img = Image.open(img_path).convert("RGB")
        
#         with open(json_path, 'r') as f:
#             data = json.load(f)
        
#         boxes = []
#         labels = []
        
#         for shape in data['shapes']:
#             label_name = shape['label']
#             if shape['shape_type'] == 'rectangle':
#                 points = shape['points']
#                 x1 = min(points[0][0], points[1][0])
#                 y1 = min(points[0][1], points[1][1])
#                 x2 = max(points[0][0], points[1][0])
#                 y2 = max(points[0][1], points[1][1])
                
#                 if label_name in NAME_TO_ID:
#                     label_id = NAME_TO_ID[label_name]
#                     boxes.append([x1, y1, x2, y2])
#                     labels.append(label_id)

#         boxes = torch.as_tensor(boxes, dtype=torch.float32)
#         labels = torch.as_tensor(labels, dtype=torch.int64)
#         image_id = torch.tensor([idx])
        
#         if len(boxes) > 0:
#             area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
#             iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
#         else:
#             area = torch.as_tensor([], dtype=torch.float32)
#             iscrowd = torch.as_tensor([], dtype=torch.int64)
#             boxes = torch.zeros((0, 4), dtype=torch.float32)
#             labels = torch.as_tensor([], dtype=torch.int64)

#         target = {}
#         target["boxes"] = boxes
#         target["labels"] = labels
#         target["image_id"] = image_id
#         target["area"] = area
#         target["iscrowd"] = iscrowd

#         if self.transforms is not None:
#             img, target = self.transforms(img, target)

#         return img, target

#     def __len__(self):
#         return len(self.imgs)

# # ---------------------------------------------------------
# # 3. モデル取得関数 (指定された重みをロードするように修正)
# # ---------------------------------------------------------
# def get_model_instance_segmentation(num_classes, weights_path):
#     # まず pretrained=False で空のモデルを作成 (デフォルトの91クラス用ヘッドがついている)
#     model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    
#     # 重みファイルの存在確認とロード
#     if os.path.exists(weights_path):
#         print(f"Loading weights from {weights_path}...")
#         device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
#         try:
#             state_dict = torch.load(weights_path, map_location=device)
#             new_state_dict = {}
            
#             for k, v in state_dict.items():
#                 # キーの変換処理: FPNとRPNの余分な階層(.0)を取り除く
#                 # backbone.fpn.inner_blocks.X.0.weight -> backbone.fpn.inner_blocks.X.weight
#                 if "backbone.fpn.inner_blocks" in k or "backbone.fpn.layer_blocks" in k:
#                     parts = k.split('.')
#                     if len(parts) >= 5 and parts[4] == '0':
#                         new_key = ".".join(parts[:4] + parts[5:])
#                         new_state_dict[new_key] = v
#                     else:
#                         new_state_dict[k] = v
                
#                 # rpn.head.conv.0.0.weight -> rpn.head.conv.weight
#                 elif "rpn.head.conv.0.0" in k:
#                     new_key = k.replace("rpn.head.conv.0.0", "rpn.head.conv")
#                     new_state_dict[new_key] = v
                
#                 # 分類ヘッド(box_predictor)の重みは除外する
#                 # (クラス数が異なるとエラーになるため、後で新規作成して初期化する)
#                 elif "roi_heads.box_predictor" in k:
#                     continue
#                 else:
#                     new_state_dict[k] = v

#             # strict=False でロード (box_predictor のキーが欠けていても無視する)
#             model.load_state_dict(new_state_dict, strict=False)
#             print("Successfully loaded backbone/RPN weights.")
            
#         except Exception as e:
#             print(f"Error loading custom weights: {e}")
#             print("Using random initialization instead (except for standard layers).")
#     else:
#         print(f"Warning: Weights file {weights_path} not found. Using random initialization.")

#     # 分類ヘッドを今回のクラス数に合わせて入れ替える
#     in_features = model.roi_heads.box_predictor.cls_score.in_features
#     model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
#     return model

# # ---------------------------------------------------------
# # 4. 学習実行
# # ---------------------------------------------------------
# def main():
#     NUM_CLASSES = len(CLASS_DEFINITIONS)
#     BATCH_SIZE = 4
#     NUM_EPOCHS = 3
#     LEARNING_RATE = 0.005
#     # 重みファイルのパスを指定
#     PRETRAINED_WEIGHTS_PATH = "/home/developer/workspace/id9_model_e50.pth"

#     device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
#     print(f"Using device: {device}")

#     # Transform
#     data_transform = get_transform(train=True)
    
#     # Datasetの準備
#     datasets = []
#     base_dir_b = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/b"
#     for i in range(1, 5): 
#         dir_path = os.path.join(base_dir_b, f"seed{i}")
#         ds = WRSDataset(dir_path, transforms=data_transform)
#         if len(ds) > 0:
#             datasets.append(ds)

#     base_dir_c = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/c"
#     for i in range(5, 21):
#         dir_path = os.path.join(base_dir_c, f"seed{i}")
#         ds = WRSDataset(dir_path, transforms=data_transform)
#         if len(ds) > 0:
#             datasets.append(ds)

#     if not datasets:
#         print("Error: No datasets found.")
#         return

#     full_dataset = torch.utils.data.ConcatDataset(datasets)
#     print(f"Total images for training: {len(full_dataset)}")

#     def collate_fn(batch):
#         return tuple(zip(*batch))

#     data_loader = torch.utils.data.DataLoader(
#         full_dataset, 
#         batch_size=BATCH_SIZE, 
#         shuffle=True, 
#         num_workers=0,
#         collate_fn=collate_fn
#     )

#     # モデルの初期化 (カスタム重みを指定)
#     model = get_model_instance_segmentation(NUM_CLASSES, PRETRAINED_WEIGHTS_PATH)
#     model.to(device)

#     # オプティマイザ設定
#     params = [p for p in model.parameters() if p.requires_grad]
#     optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)
#     lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

#     print("Start training with Custom Pretrained Weights and Data Augmentation...")
#     for epoch in range(NUM_EPOCHS):
#         model.train()
#         epoch_loss = 0
        
#         for i, (images, targets) in enumerate(data_loader):
#             images = list(image.to(device) for image in images)
#             targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

#             loss_dict = model(images, targets)
#             losses = sum(loss for loss in loss_dict.values())

#             optimizer.zero_grad()
#             losses.backward()
#             optimizer.step()

#             epoch_loss += losses.item()
            
#             if i % 50 == 0:
#                 print(f"Epoch: {epoch+1}, Iter: {i}, Loss: {losses.item():.4f}")

#         lr_scheduler.step()
#         print(f"Epoch {epoch+1} finished. Average Loss: {epoch_loss / len(data_loader):.4f}")

#     torch.save(model.state_dict(), "finetuned_model_augmented_custom.pth")
#     print("Model saved to finetuned_model_augmented_custom.pth")

# if __name__ == "__main__":
#     main()















# import os
# import json
# import torch
# import torch.utils.data
# import cv2
# import numpy as np
# from PIL import Image
# import torchvision
# from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
# # torchvision.transforms は画像単体用なので、物体検出用にラップして使います
# import torchvision.transforms as T
# import random

# # ---------------------------------------------------------
# # 1. クラス定義とIDのマッピング (変更なし)
# # ---------------------------------------------------------
# CLASS_DEFINITIONS = [
#     {"name": "background", "train_dataset_name": "__background__"},
#     {"name": "cracker_box", "train_dataset_name": "Cheez-it cracker box"},
#     {"name": "sugar_box", "train_dataset_name": "Domino sugar box"},
#     {"name": "pudding_box", "train_dataset_name": "Jell-o chocolate pudding box"},
#     {"name": "gelatin_box", "train_dataset_name": "Jell-o strawberry gelatin box"},
#     {"name": "potted_meat_can", "train_dataset_name": "Spam potted meat can"},
#     {"name": "master_chef_can", "train_dataset_name": "Master chef coffee can"},
#     {"name": "tuna_fish_can", "train_dataset_name": "Starkist tuna fish can"},
#     {"name": "chips_can", "train_dataset_name": "Pringles chips can"},
#     {"name": "mustard_bottle", "train_dataset_name": "Frenchs mustard bottle"},
#     {"name": "tomato_soup_can", "train_dataset_name": "Tomato soup can"},
#     {"name": "banana", "train_dataset_name": "Plastic banana"},
#     {"name": "strawberry", "train_dataset_name": "Plastic strawberry"},
#     {"name": "apple", "train_dataset_name": "Plastic apple"},
#     {"name": "lemon", "train_dataset_name": "Plastic lemon"},
#     {"name": "peach", "train_dataset_name": "Plastic peach"},
#     {"name": "pear", "train_dataset_name": "Plastic pear"},
#     {"name": "orange", "train_dataset_name": "Plastic orange"},
#     {"name": "plum", "train_dataset_name": "Plastic plum"},
#     {"name": "windex_bottle", "train_dataset_name": "Windex Spray bottle"},
#     {"name": "bleach_cleanser", "train_dataset_name": "Srub cleanser bottle"},
#     {"name": "sponge", "train_dataset_name": "Scotch brite dobie sponge"},
#     {"name": "pitcher_base", "train_dataset_name": "Pitcher base"},
#     {"name": "pitcher_lid", "train_dataset_name": "Pitcher lid"},
#     {"name": "plate", "train_dataset_name": "Plate"},
#     {"name": "bowl", "train_dataset_name": "Bowl"},
#     {"name": "fork", "train_dataset_name": "Fork"},
#     {"name": "spoon", "train_dataset_name": "Spoon"},
#     {"name": "spatula", "train_dataset_name": "Spatula"},
#     {"name": "wine_glass", "train_dataset_name": "Wine glass"},
#     {"name": "mug", "train_dataset_name": "Mug"},
#     {"name": "large_marker", "train_dataset_name": "Large marker"},
#     {"name": "small_marker", "train_dataset_name": "Small marker"},
#     {"name": "padlock", "train_dataset_name": "Keys (from the Padlock)"},
#     {"name": "bolt_and_nut", "train_dataset_name": "Bolt and nut"},
#     {"name": "clamp", "train_dataset_name": "Clamps"},
#     {"name": "credit_card_blank", "train_dataset_name": "Credit card blank"},
#     {"name": "mini_soccer_ball", "train_dataset_name": "Mini soccer ball"},
#     {"name": "softball", "train_dataset_name": "Soft ball"},
#     {"name": "baseball", "train_dataset_name": "Baseball"},
#     {"name": "tennis_ball", "train_dataset_name": "Tennis ball"},
#     {"name": "racquetball", "train_dataset_name": "Racquetball"},
#     {"name": "golf_ball", "train_dataset_name": "Golf ball"},
#     {"name": "marble", "train_dataset_name": "Marbles"},
#     {"name": "cup", "train_dataset_name": "Cups"},
#     {"name": "foam_brick", "train_dataset_name": "Foam brick"},
#     {"name": "dice", "train_dataset_name": "Dice"},
#     {"name": "rope", "train_dataset_name": "Rope"},
#     {"name": "chain", "train_dataset_name": "Chain"},
#     {"name": "rubiks_cube", "train_dataset_name": "Rubiks cube"},
#     {"name": "colored_wood_block", "train_dataset_name": "Colored wood blocks"},
#     {"name": "nine_hole_peg_test", "train_dataset_name": "9-peg-hole test"},
#     {"name": "toy_airplane", "train_dataset_name": "Toy airplane"},
#     {"name": "lego_duplo", "train_dataset_name": "Lego duplo"},
#     {"name": "magazine", "train_dataset_name": "Magazine"},
#     {"name": "black_t_shirt", "train_dataset_name": "Black t-shirt"},
#     {"name": "timer", "train_dataset_name": "Timer"},
#     {"name": "unknown", "train_dataset_name": "Unknown"},
#     {"name": "object", "train_dataset_name": "object"}
# ]

# NAME_TO_ID = {item["train_dataset_name"]: i for i, item in enumerate(CLASS_DEFINITIONS)}

# # ---------------------------------------------------------
# # NEW: データ拡張用のカスタムTransforms
# # ---------------------------------------------------------
# class Compose(object):
#     def __init__(self, transforms):
#         self.transforms = transforms

#     def __call__(self, image, target):
#         for t in self.transforms:
#             image, target = t(image, target)
#         return image, target

# class ToTensor(object):
#     def __call__(self, image, target):
#         image = T.functional.to_tensor(image)
#         return image, target

# class RandomHorizontalFlip(object):
#     def __init__(self, prob=0.5):
#         self.prob = prob

#     def __call__(self, image, target):
#         if random.random() < self.prob:
#             height, width = image.size
#             image = image.transpose(Image.FLIP_LEFT_RIGHT)
#             bbox = target["boxes"]
#             # ボックスのX座標を反転: x' = width - x
#             # 元の bbox: [x1, y1, x2, y2] -> 反転後: [width - x2, y1, width - x1, y2]
#             bbox[:, [0, 2]] = width - bbox[:, [2, 0]]
#             target["boxes"] = bbox
#         return image, target

# class ColorJitter(object):
#     """
#     明るさ、コントラスト、彩度、色相をランダムに変化させる。
#     ボックス座標には影響しない。
#     """
#     def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
#         self.jitter = T.ColorJitter(brightness, contrast, saturation, hue)

#     def __call__(self, image, target):
#         image = self.jitter(image)
#         return image, target

# # 学習用と検証用でTransformを切り替える関数
# def get_transform(train):
#     transforms = []
#     if train:
#         # 学習時はデータ拡張を行う
#         # 1. 色調の変化 (ロバスト性向上)
#         transforms.append(ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
#         # 2. ランダムな左右反転
#         transforms.append(RandomHorizontalFlip(0.5))
    
#     # 最後に必ずTensor変換を行う
#     transforms.append(ToTensor())
#     return Compose(transforms)


# # ---------------------------------------------------------
# # 2. Datasetクラス (Transformsの適用方法を変更)
# # ---------------------------------------------------------
# class WRSDataset(torch.utils.data.Dataset):
#     def __init__(self, root_dir, transforms=None):
#         self.root_dir = root_dir
#         self.transforms = transforms
#         self.imgs = []
#         if os.path.exists(root_dir):
#             all_files = sorted(os.listdir(root_dir))
#             for f in all_files:
#                 if f.endswith(".png"):
#                     json_name = f.replace(".png", ".json")
#                     if json_name in all_files:
#                         self.imgs.append(f)
#         else:
#             print(f"Warning: Directory not found: {root_dir}")

#     def __getitem__(self, idx):
#         img_filename = self.imgs[idx]
#         json_filename = img_filename.replace(".png", ".json")
        
#         img_path = os.path.join(self.root_dir, img_filename)
#         json_path = os.path.join(self.root_dir, json_filename)

#         img = Image.open(img_path).convert("RGB")
        
#         with open(json_path, 'r') as f:
#             data = json.load(f)
        
#         boxes = []
#         labels = []
        
#         for shape in data['shapes']:
#             label_name = shape['label']
#             if shape['shape_type'] == 'rectangle':
#                 points = shape['points']
#                 # 座標の正規化（左上 < 右下 になるように）
#                 x1 = min(points[0][0], points[1][0])
#                 y1 = min(points[0][1], points[1][1])
#                 x2 = max(points[0][0], points[1][0])
#                 y2 = max(points[0][1], points[1][1])
                
#                 if label_name in NAME_TO_ID:
#                     label_id = NAME_TO_ID[label_name]
#                     boxes.append([x1, y1, x2, y2])
#                     labels.append(label_id)

#         boxes = torch.as_tensor(boxes, dtype=torch.float32)
#         labels = torch.as_tensor(labels, dtype=torch.int64)
#         image_id = torch.tensor([idx])
        
#         if len(boxes) > 0:
#             area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
#             iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
#         else:
#             area = torch.as_tensor([], dtype=torch.float32)
#             iscrowd = torch.as_tensor([], dtype=torch.int64)
#             boxes = torch.zeros((0, 4), dtype=torch.float32)
#             labels = torch.as_tensor([], dtype=torch.int64)

#         target = {}
#         target["boxes"] = boxes
#         target["labels"] = labels
#         target["image_id"] = image_id
#         target["area"] = area
#         target["iscrowd"] = iscrowd

#         # -----------------------------------------------
#         # 変更点: transformsにimgとtargetの両方を渡す
#         # -----------------------------------------------
#         if self.transforms is not None:
#             img, target = self.transforms(img, target)

#         return img, target

#     def __len__(self):
#         return len(self.imgs)

# # ---------------------------------------------------------
# # 3. モデル取得関数 (変更なし)
# # ---------------------------------------------------------
# def get_model_instance_segmentation(num_classes):
#     model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
#     in_features = model.roi_heads.box_predictor.cls_score.in_features
#     model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
#     return model

# # ---------------------------------------------------------
# # 4. 学習実行
# # ---------------------------------------------------------
# def main():
#     NUM_CLASSES = len(CLASS_DEFINITIONS)
#     BATCH_SIZE = 4
#     NUM_EPOCHS = 10
#     LEARNING_RATE = 0.005

#     device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
#     print(f"Using device: {device}")

#     # -----------------------------------------------------
#     # データ拡張を含んだTransformを取得
#     # -----------------------------------------------------
#     data_transform = get_transform(train=True)
    
#     datasets = []

#     # ディレクトリ b: seed1 ~ seed4
#     base_dir_b = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/b"
#     for i in range(1, 5): 
#         dir_path = os.path.join(base_dir_b, f"seed{i}")
#         ds = WRSDataset(dir_path, transforms=data_transform)
#         if len(ds) > 0:
#             datasets.append(ds)

#     # ディレクトリ c: seed5 ~ seed20
#     base_dir_c = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/c"
#     for i in range(5, 21):
#         dir_path = os.path.join(base_dir_c, f"seed{i}")
#         ds = WRSDataset(dir_path, transforms=data_transform)
#         if len(ds) > 0:
#             datasets.append(ds)

#     if not datasets:
#         print("Error: No datasets found.")
#         return

#     full_dataset = torch.utils.data.ConcatDataset(datasets)
#     print(f"Total images for training: {len(full_dataset)}")

#     def collate_fn(batch):
#         return tuple(zip(*batch))

#     data_loader = torch.utils.data.DataLoader(
#         full_dataset, 
#         batch_size=BATCH_SIZE, 
#         shuffle=True, 
#         num_workers=0,
#         collate_fn=collate_fn
#     )

#     model = get_model_instance_segmentation(NUM_CLASSES)
#     model.to(device)

#     params = [p for p in model.parameters() if p.requires_grad]
#     optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)
#     lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

#     print("Start training with Data Augmentation...")
#     for epoch in range(NUM_EPOCHS):
#         model.train()
#         epoch_loss = 0
        
#         for i, (images, targets) in enumerate(data_loader):
#             images = list(image.to(device) for image in images)
#             targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

#             loss_dict = model(images, targets)
#             losses = sum(loss for loss in loss_dict.values())

#             optimizer.zero_grad()
#             losses.backward()
#             optimizer.step()

#             epoch_loss += losses.item()
            
#             if i % 50 == 0:
#                 print(f"Epoch: {epoch+1}, Iter: {i}, Loss: {losses.item():.4f}")

#         lr_scheduler.step()
#         print(f"Epoch {epoch+1} finished. Average Loss: {epoch_loss / len(data_loader):.4f}")

#     torch.save(model.state_dict(), "finetuned_model_augmented.pth")
#     print("Model saved to finetuned_model_augmented.pth")

# if __name__ == "__main__":
#     main()











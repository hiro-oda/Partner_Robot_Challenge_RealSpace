import os
import json
import torch
import torchvision
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision import transforms

# ---------------------------------------------------------
# 1. 設定とクラス定義
# ---------------------------------------------------------
# テストデータのパス
TEST_DIR = "/home/developer/workspace/pretrain/hsr_sim_obj_1000/a/test"
# モデルのパス (エラーが出たモデルのパスを指定してください)
MODEL_PATH = "/home/developer/workspace/id9_model_e50.pth" 
# 結果画像を保存するディレクトリ
OUTPUT_DIR = "id9_model_output_images"
# 検出の閾値
SCORE_THRESHOLD = 0.5
# 正解とみなすIoUの閾値
IOU_THRESHOLD = 0.5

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
ID_TO_NAME = {i: item["train_dataset_name"] for i, item in enumerate(CLASS_DEFINITIONS)}

# ---------------------------------------------------------
# 2. モデル読み込み関数
# ---------------------------------------------------------
def get_model_instance_segmentation(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

# ---------------------------------------------------------
# 3. 評価用ユーティリティ
# ---------------------------------------------------------
def calculate_iou(box1, box2):
    # box: [x1, y1, x2, y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def load_ground_truth(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    gt_boxes = []
    gt_labels = []
    
    for shape in data['shapes']:
        label_name = shape['label']
        if shape['shape_type'] == 'rectangle':
            points = shape['points']
            x1 = min(points[0][0], points[1][0])
            y1 = min(points[0][1], points[1][1])
            x2 = max(points[0][0], points[1][0])
            y2 = max(points[0][1], points[1][1])
            
            if label_name in NAME_TO_ID:
                gt_boxes.append([x1, y1, x2, y2])
                gt_labels.append(NAME_TO_ID[label_name])
    
    return gt_boxes, gt_labels

# ---------------------------------------------------------
# 4. メイン処理
# ---------------------------------------------------------
def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    # ディレクトリ作成
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # モデル構造の準備
    num_classes = len(CLASS_DEFINITIONS)
    model = get_model_instance_segmentation(num_classes)
    
    # ---------------------------------------------------------
    # 修正箇所: state_dictのキー不一致を解消してロード
    # ---------------------------------------------------------
    if os.path.exists(MODEL_PATH):
        try:
            # 1. 保存されたstate_dictを読み込む
            state_dict = torch.load(MODEL_PATH, map_location=device)
            
            # 2. キーの変換を行う
            new_state_dict = {}
            for k, v in state_dict.items():
                # FPNブロックの修正: backbone.fpn.inner_blocks.X.0.weight -> backbone.fpn.inner_blocks.X.weight
                if "backbone.fpn.inner_blocks" in k or "backbone.fpn.layer_blocks" in k:
                    parts = k.split('.')
                    # 例: ['backbone', 'fpn', 'inner_blocks', '0', '0', 'weight']
                    # インデックス4にある余分な '0' を削除する
                    if len(parts) >= 5 and parts[4] == '0':
                        new_key = ".".join(parts[:4] + parts[5:])
                        new_state_dict[new_key] = v
                    else:
                        new_state_dict[k] = v
                
                # RPNヘッドの修正: rpn.head.conv.0.0.weight -> rpn.head.conv.weight
                elif "rpn.head.conv.0.0" in k:
                    new_key = k.replace("rpn.head.conv.0.0", "rpn.head.conv")
                    new_state_dict[new_key] = v
                
                # その他のキーはそのまま
                else:
                    new_state_dict[k] = v

            # 3. 修正したstate_dictをモデルにロード
            model.load_state_dict(new_state_dict)
            print(f"Successfully loaded model from {MODEL_PATH} with key adaptation.")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return
    else:
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return

    model.to(device)
    model.eval()

    # 評価変数の初期化
    total_tp = 0
    total_fp = 0
    total_fn = 0
    image_count = 0

    transform = transforms.ToTensor()

    # テストディレクトリのファイルを走査
    if not os.path.exists(TEST_DIR):
        print(f"Error: Test directory '{TEST_DIR}' not found.")
        return

    files = sorted(os.listdir(TEST_DIR))
    
    for filename in files:
        if not (filename.endswith(".jpg") or filename.endswith(".png")):
            continue

        image_path = os.path.join(TEST_DIR, filename)
        json_path = os.path.join(TEST_DIR, os.path.splitext(filename)[0] + ".json")

        # 画像読み込み
        img_pil = Image.open(image_path).convert("RGB")
        img_tensor = transform(img_pil).to(device)

        # 推論実行
        with torch.no_grad():
            prediction = model([img_tensor])[0]

        # 予測結果のフィルタリング
        pred_boxes = prediction['boxes'].cpu().numpy()
        pred_labels = prediction['labels'].cpu().numpy()
        pred_scores = prediction['scores'].cpu().numpy()

        keep_indices = pred_scores > SCORE_THRESHOLD
        pred_boxes = pred_boxes[keep_indices]
        pred_labels = pred_labels[keep_indices]
        pred_scores = pred_scores[keep_indices]

        # 正解データの読み込み（存在する場合）
        gt_boxes = []
        gt_labels = []
        if os.path.exists(json_path):
            gt_boxes, gt_labels = load_ground_truth(json_path)

        # -----------------------------------------------------
        # 評価 (Precision/Recallの簡易計算)
        # -----------------------------------------------------
        matched_gt_indices = set()
        matched_pred_indices = set()

        if len(gt_boxes) > 0:
            for i, gb in enumerate(gt_boxes):
                best_iou = 0
                best_pred_idx = -1
                
                for j, pb in enumerate(pred_boxes):
                    if j in matched_pred_indices:
                        continue 
                    if pred_labels[j] != gt_labels[i]:
                        continue 

                    iou = calculate_iou(gb, pb)
                    if iou > best_iou:
                        best_iou = iou
                        best_pred_idx = j
                
                if best_iou >= IOU_THRESHOLD:
                    matched_gt_indices.add(i)
                    matched_pred_indices.add(best_pred_idx)

        tp = len(matched_gt_indices)
        fp = len(pred_boxes) - len(matched_pred_indices)
        fn = len(gt_boxes) - len(matched_gt_indices)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        image_count += 1

        print(f"[{filename}] Detected: {len(pred_boxes)}, GT: {len(gt_boxes)} | TP: {tp}, FP: {fp}, FN: {fn}")

        # -----------------------------------------------------
        # 可視化と保存
        # -----------------------------------------------------
        img_cv = np.array(img_pil)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

        # 正解ボックス（緑）
        for i, box in enumerate(gt_boxes):
            x1, y1, x2, y2 = map(int, box)
            label_id = gt_labels[i]
            label_name = ID_TO_NAME.get(label_id, "Unknown")
            
            cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_cv, f"GT: {label_name}", (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 予測ボックス（赤）
        for i, box in enumerate(pred_boxes):
            x1, y1, x2, y2 = map(int, box)
            label_id = pred_labels[i]
            score = pred_scores[i]
            label_name = ID_TO_NAME.get(label_id, "Unknown")
            
            cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_cv, f"{label_name} ({score:.2f})", (x1, y2 + 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, img_cv)

    # -----------------------------------------------------
    # 最終結果出力
    # -----------------------------------------------------
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("-" * 50)
    print(f"Evaluation Results over {image_count} images:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1_score:.4f}")
    print(f"Images saved to: {OUTPUT_DIR}")
    print("-" * 50)

if __name__ == "__main__":
    main()
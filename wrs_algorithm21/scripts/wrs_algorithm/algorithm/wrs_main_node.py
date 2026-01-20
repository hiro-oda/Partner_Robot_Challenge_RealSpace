#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WRS環境内でロボットを動作させるためのメインプログラム
"""

from __future__ import unicode_literals, print_function, division, absolute_import
import json
import os
from select import select
import traceback
from turtle import pos
import rospy
import rospkg
import tf2_ros
from std_msgs.msg import String
from detector_msgs.srv import (
    SetTransformFromBBox, SetTransformFromBBoxRequest,
    GetObjectDetection, GetObjectDetectionRequest)
from wrs_algorithm.util import omni_base, whole_body, gripper
import math

from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Point:
    x: float
    y: float

    def __lt__(self, other):
        return (self.x, self.y) < (other.x, other.y)
    def __add__(self, other): return Point(self.x + other.x, self.y + other.y)
    def __sub__(self, other): return Point(self.x - other.x, self.y - other.y)
    def __mul__(self, f): return Point(self.x * f, self.y * f)
    def __truediv__(self, f): return Point(self.x / f, self.y / f)
    def norm(self): return self.x**2 + self.y**2
    def abs(self): return math.sqrt(self.norm())
    def dist(self, other): return (self - other).abs()
    def normalize(self):
        mag = self.abs()
        return self / mag if mag != 0 else Point(0,0)
    def rotate90(self): return Point(-self.y, self.x)
    def __eq__(self, other): return abs(self.x - other.x) < 1e-6 and abs(self.y - other.y) < 1e-6
    def __hash__(self): return hash((round(self.x, 6), round(self.y, 6)))
    def __str__(self): return f"({self.x:.3f}, {self.y:.3f})"


class WrsMainController(object):
    """
    WRSのシミュレーション環境内でタスクを実行するクラス
    """
    IGNORE_LIST = []
    GRASP_TF_NAME = "object_grasping"
    GRASP_BACK_SAFE = {"z": 0.05, "xy": 0.3}
    GRASP_BACK = {"z": 0.05, "xy": 0.1}
    HAND_PALM_OFFSET = 0.05  # hand_palm_linkは指の付け根なので、把持のために少しずらす必要がある
    HAND_PALM_Z_OFFSET = 0.075
    DETECT_CNT = 5
    TROFAST_Y_OFFSET = 0.3

    ORIENTATION_LABELS = {
            "small_marker",
            "large_marker",
            "fork",
            "spoon",
        }

    CATEGORY_TO_PLACE_AND_POSE = {
            # Food → トレイの上
            "food":        ("tray_a_place", "put_on_tray"),

            # Kitchen → Container A
            "kitchen":     ("container_a_place", "put_in_container"),

            # Tool → Drawer top/bottom（とりあえず top に集約しても良い）
            "tool":        ("drawer_bottom_place", "put_in_drawer"),

            # Shape → Drawer left
            "shape":       ("drawer_place", "put_in_drawer"),

            # Task → Bin A
            "task":        ("bin_a_place", "put_in_bin"),

            # Orientation-based → Container B（縦置き）
            "orientation": ("container_b_place", "put_vertical"),

            # Unknown → Bin B
            "default":     ("bin_b_place", "put_in_bin"),
    }
    DRAWER_HANDLES = {
        "left": {
            "name": "Drawer left",
            "pose": [0.50, -0.28, 0.285, -90.0, 90.0, 0.0],
            "amount": 1.2,
        },
        "top": {
            "name": "Drawer top",
            "pose": [0.15, -0.29, 0.55, -90.0, 90.0, 0.0],
            "amount": 1.02,
        },
        "bottom": {
            "name": "Drawer bottom",
            "pose": [0.15, -0.29, 0.285, -90.0, 90.0, 0.0],
            "amount": 1.1,
        },
    }

    def __init__(self):
        # 変数の初期化
        self.instruction_list = []
        self.detection_list = []

        # configファイルの受信
        self.coordinates = self.load_json(self.get_path(["config", "coordinates.json"]))
        self.poses = self.load_json(self.get_path(["config", "poses.json"]))
        self.LABEL_TO_CATEGORY = self.load_json(self.get_path(["config", "category.json"]))

        # ROS通信関連の初期化
        tf_from_bbox_srv_name = "set_tf_from_bbox"
        rospy.wait_for_service(tf_from_bbox_srv_name)
        self.tf_from_bbox_clt = rospy.ServiceProxy(tf_from_bbox_srv_name, SetTransformFromBBox)

        obj_detection_name = "detection/get_object_detection"
        rospy.wait_for_service(obj_detection_name)
        self.detection_clt = rospy.ServiceProxy(obj_detection_name, GetObjectDetection)

        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.instruction_sub = rospy.Subscriber("/message",    String, self.instruction_cb, queue_size=10)
        self.detection_sub   = rospy.Subscriber("/detect_msg", String, self.detection_cb,   queue_size=10)

        self.food_count = 0

    @staticmethod
    def get_path(pathes, package="wrs_algorithm"):
        """
        ROSパッケージ名とファイルまでのパスを指定して、ファイルのパスを取得する
        """
        if not pathes:  # check if the list is empty
            rospy.logerr("Can NOT resolve file path.")
            raise ValueError("You must specify the path to file.")
        pkg_path = rospkg.RosPack().get_path(package)
        path = os.path.join(*pathes)
        return os.path.join(pkg_path, path)

    @staticmethod
    def load_json(path):
        """
        jsonファイルを辞書型で読み込む
        """
        with open(path, "r") as json_file:
            return json.load(json_file)

    def instruction_cb(self, msg):
        """
        指示文を受信する
        """
        rospy.loginfo("instruction received. [%s]", msg.data)
        self.instruction_list.append(msg.data)

    def detection_cb(self, msg):
        """
        検出結果を受信する
        """
        rospy.loginfo("received [Collision detected with %s]", msg.data)
        self.detection_list.append(msg.data)

    def get_relative_coordinate(self, parent, child):
        """
        tfで相対座標を取得する
        """
        try:
            # 4秒待機して各tfが存在すれば相対関係をセット
            trans = self.tf_buffer.lookup_transform(parent, child,rospy.Time.now(),rospy.Duration(4.0))
            return trans.transform
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            log_str = "failed to get transform between [{}] and [{}]\n".format(parent, child)
            log_str += traceback.format_exc()
            rospy.logerr(log_str)
            return None

    def goto_name(self, name):
        """
        waypoint名で指定された場所に移動する
        """
        if name in self.coordinates["positions"].keys():
            pos = self.coordinates["positions"][name]
            rospy.loginfo("go to [%s](%.2f, %.2f, %.2f)", name, pos[0], pos[1], pos[2])
            return omni_base.go_abs(pos[0], pos[1], pos[2])

        rospy.logerr("unknown waypoint name [%s]", name)
        return False

    def goto_pos(self, pos):
        """
        waypoint名で指定された場所に移動する
        """
        rospy.loginfo("go to [raw_pos](%.2f, %.2f, %.2f)", pos[0], pos[1], pos[2])
        return omni_base.go_abs(pos[0], pos[1], pos[2])

    def change_pose(self, name):
        """
        指定された姿勢名に遷移する
        """
        if name in self.poses.keys():
            rospy.loginfo("change pose to [%s]", name)
            return whole_body.move_to_joint_positions(self.poses[name])

        rospy.logerr("unknown pose name [%s]", name)
        return False

    def check_positions(self):
        """
        読み込んだ座標ファイルの座標を巡回する
        """
        whole_body.move_to_go()
        for wp_name in self.coordinates["routes"]["test"]:
            self.goto_name(wp_name)
            rospy.sleep(0.1)

    def get_latest_detection(self):
        """
        最新の認識結果が到着するまで待つ
        """
        res = self.detection_clt(GetObjectDetectionRequest())
        return res.bboxes

    def get_grasp_coordinate(self, bbox):
        """
        BBox情報から把持座標を取得する
        """
        # BBox情報からtfを生成して、座標を取得
        self.tf_from_bbox_clt.call(            SetTransformFromBBoxRequest(bbox=bbox, frame=self.GRASP_TF_NAME))
        rospy.sleep(0.5)  # tfが安定するのを待つ
        return self.get_relative_coordinate("map", self.GRASP_TF_NAME).translation

    @classmethod
    def get_most_graspable_bbox(cls, obj_list):
        """
        最も把持が行えそうなbboxを一つ返す。
        """
        # objが一つもない場合は、Noneを返す
        obj = cls.get_most_graspable_obj(obj_list)
        if obj is None: return None
        return obj["bbox"]

    @classmethod
    def get_most_graspable_obj(cls, obj_list):
        """
        把持すべきscoreが最も高い物体を返す。
        """
        extracted = []
        extract_str = "detected object list\n"
        ignore_str = ""
        for obj in obj_list:
            info_str = "{:<15}({:.2%}, {:3d}, {:3d}, {:3d}, {:3d})\n".format(obj.label, obj.score, obj.x, obj.y, obj.w, obj.h)
            if obj.label in cls.IGNORE_LIST:
                ignore_str += "- ignored  : " + info_str
            else:
                score = cls.calc_score_bbox(obj)
                extracted.append({"bbox": obj, "score": score, "label": obj.label})
                extract_str += "- extracted: {:07.3f} ".format(score) + info_str

        rospy.loginfo(extract_str + ignore_str)

        # つかむべきかのscoreが一番高い物体を返す
        for obj_info in sorted(extracted, key=lambda x: x["score"], reverse=True):
            obj      = obj_info["bbox"]
            info_str = "{} ({:.2%}, {:3d}, {:3d}, {:3d}, {:3d})\n".format(obj.label, obj.score, obj.x, obj.y, obj.w, obj.h )
            rospy.loginfo("selected bbox: " + info_str)
            return obj_info

        # objが一つもない場合は、Noneを返す
        return None

    @classmethod
    def calc_score_bbox(cls, bbox):
        """
        detector_msgs/BBoxのスコアを計算する
        """
        gravity_x = bbox.x + bbox.w / 2
        gravity_y = bbox.y + bbox.h / 2
        xy_diff   = abs(320- gravity_x) / 320 + abs(360 - gravity_y) / 240

        return 1 / xy_diff

    @classmethod
    def get_most_graspable_bboxes_by_label(cls, obj_list, label):
        """
        label名が一致するオブジェクトの中から最も把持すべき物体のbboxを返す
        """
        match_objs = [obj for obj in obj_list if obj.label in label]
        if not match_objs:
            rospy.logwarn("Cannot find a object which labeled with similar name.")
            return None
        return cls.get_most_graspable_bbox(match_objs)

    @staticmethod
    def extract_target_obj_and_person(instruction):
        """
        指示文から対象となる物体名称を抽出する
        """
        #TODO: 関数は未完成です。引数のinstructionを利用すること
        rospy.loginfo("[extract_target_obj_and_person] instruction:"+  instruction)
        # 文の一例は　"mustard_bottle to person left"
        instruction_words = list(instruction.split())
        target_obj    = instruction_words[0]
        target_person = instruction_words[-1]

        return target_obj, target_person

    def grasp_from_side(self, pos_x, pos_y, pos_z, yaw, pitch, roll, preliminary="-y", retreat_dist = None):
        """
        把持の一連の動作を行う

        NOTE: tall_tableに対しての予備動作を生成するときはpreliminary="-y"と設定することになる。
        """
        if preliminary not in [ "+y", "-y", "+x", "-x" ]: raise RuntimeError("unnkown graps preliminary type [{}]".format(preliminary))

        rospy.loginfo("move hand to grasp (%.2f, %.2f, %.2f)", pos_x, pos_y, pos_z)

        safe_dist = retreat_dist if retreat_dist is not None else self.GRASP_BACK_SAFE["xy"]

        grasp_back_safe = {"x": pos_x, "y": pos_y, "z": pos_z + self.GRASP_BACK["z"]}
        grasp_back = {"x": pos_x, "y": pos_y, "z": pos_z + self.GRASP_BACK["z"]}
        grasp_pos = {"x": pos_x, "y": pos_y, "z": pos_z}

        if "+" in preliminary:
            sign = 1
        elif "-" in preliminary:
            sign = -1

        if "x" in preliminary:
            grasp_back_safe["x"] += sign * safe_dist
            grasp_back["x"] += sign * self.GRASP_BACK["xy"]
        elif "y" in preliminary:
            grasp_back_safe["y"] += sign * safe_dist
            grasp_back["y"] += sign * self.GRASP_BACK["xy"]

        gripper.command(1)
        whole_body.move_end_effector_pose(grasp_back_safe["x"], grasp_back_safe["y"], grasp_back_safe["z"], yaw, pitch, roll)
        whole_body.move_end_effector_pose( grasp_back["x"], grasp_back["y"], grasp_back["z"], yaw, pitch, roll)
        whole_body.move_end_effector_pose(
            grasp_pos["x"], grasp_pos["y"], grasp_pos["z"], yaw, pitch, roll)
        gripper.command(0)
        whole_body.move_end_effector_pose(grasp_back_safe["x"], grasp_back_safe["y"], grasp_back_safe["z"], yaw, pitch, roll)

    def grasp_from_front_side(self, grasp_pos, retreat_dist = None):
        """
        正面把持を行う
        ややアームを下に向けている
        """
        grasp_pos.y -= self.HAND_PALM_OFFSET
        rospy.loginfo("grasp_from_front_side (%.2f, %.2f, %.2f)",grasp_pos.x, grasp_pos.y, grasp_pos.z)
        self.grasp_from_side(grasp_pos.x, grasp_pos.y, grasp_pos.z, -90, -100, 0, "-y", retreat_dist= retreat_dist)

    def grasp_from_upper_side(self, grasp_pos):
        """
        上面から把持を行う
        オブジェクトに寄るときは、y軸から近づく上面からは近づかない
        """
        grasp_pos.z += self.HAND_PALM_Z_OFFSET
        rospy.loginfo("grasp_from_upper_side (%.2f, %.2f, %.2f)",grasp_pos.x, grasp_pos.y, grasp_pos.z)
        self.grasp_from_side(grasp_pos.x, grasp_pos.y, grasp_pos.z, -90, -160, 0, "-y")

    def exec_graspable_method(self, grasp_pos, label=""):
        """
        task1専用:posの位置によって把持方法を判定し実行する。
        """
        method = None
        graspable_y = 1.85  # これ以上奥は把持できない
        desk_y = 1.5
        desk_z = 0.35

        # 把持禁止判定
        if graspable_y < grasp_pos.y and desk_z > grasp_pos.z:
            return False
        
        if label in ["large_marker", "small_marker", "fork", "spoon"]:
            whole_body.move_to_joint_positions({'wrist_roll_joint': -1.57})

        if label in ["cup", "frisbee", "bowl"]:
            # bowlの張り付き対策
            self.grasp_from_upper_side(grasp_pos)
        else:
            if desk_y < grasp_pos.y and desk_z > grasp_pos.z:
                # 机の下である場合
                self.grasp_from_front_side(grasp_pos, retreat_dist= 0.6)
            else:
                self.grasp_from_upper_side(grasp_pos)

        return True

    def put_in_place(self, place, into_pose, label=""):
        """
        物体を指定した配置場所に置く。

        :param place: 移動先の waypoint 名（coordinates.json のキー）
        :param into_pose: 配置時にとるポーズ名（poses.json のキー）
        :param label: 置こうとしている物体のラベル（オプション）
        """
        # 1. 配置場所の方を向く
        self.change_pose("look_at_near_floor")
        self.goto_name(place)

        # 2. 一度ニュートラルに戻してから、配置用ポーズへ
        self.change_pose("all_neutral")
        self.change_pose(into_pose)

        # 3. 物体を離す
        if label == "bowl":
            rospy.loginfo("Executing special release sequence for 'bowl'.")
            for _ in range(2):
                gripper.command(1)
                rospy.sleep(0.2)
                gripper.command(0)
                rospy.sleep(0.2)
            gripper.command(1)
        else:
            gripper.command(1)

        rospy.sleep(1)

        # 4. 再びニュートラルへ
        self.change_pose("all_neutral")


    def pull_out_trofast(self, x, y, z, yaw, pitch, roll, amount=1.0):
        """
        trofastの引き出しを引き出す.

        :param amount: 引き出す量の倍率（1.0 が基準、>1.0 でより大きく）
        """
        safe_amount = max(0.0, min(amount, 2.0))
        stroke = self.TROFAST_Y_OFFSET * safe_amount

        self.goto_name("stair_like_drawer")
        rospy.sleep(1.0)
        self.change_pose("grasp_on_table")
        gripper.command(1)

        # 奥側 → 取っ手 → 手前側 へ移動して引き出す
        whole_body.move_end_effector_pose(
            x, y + stroke, z, yaw, pitch, roll
        )
        whole_body.move_end_effector_pose(
            x, y, z, yaw, pitch, roll
        )
        gripper.command(0)
        whole_body.move_end_effector_pose(
            x, y + stroke, z, yaw, pitch, roll
        )
        gripper.command(1)

        self.change_pose("all_neutral")


    # def push_in_trofast(self, pos_x, pos_y, pos_z, yaw, pitch, roll, amount=1.0):
    #     """
    #     trofastの引き出しを押し込む.

    #     :param amount: 押し込む量の倍率（1.0 が基準、<1.0 で“少しだけ戻す”）
    #     """
    #     safe_amount = max(0.0, min(amount, 2.0))
    #     stroke_near = self.TROFAST_Y_OFFSET * safe_amount
    #     stroke_far = stroke_near * 1.5

    #     self.goto_name("stair_like_drawer")
    #     self.change_pose("grasp_on_table")
    #     pos_y += self.HAND_PALM_OFFSET

    #     # 引き出しの手前 → 少し奥 → さらに奥へ押し込む
    #     whole_body.move_end_effector_pose(
    #         pos_x, pos_y + stroke_far, pos_z, yaw, pitch, roll
    #     )
    #     gripper.command(0)
    #     whole_body.move_end_effector_pose(
    #         pos_x, pos_y + stroke_near, pos_z, yaw, pitch, roll
    #     )
    #     whole_body.move_end_effector_pose(
    #         pos_x, pos_y, pos_z, yaw, pitch, roll
    #     )

    #     self.change_pose("all_neutral")


    def open_single_drawer(self, drawer_id, amount=None):
        """
        指定した1つの引き出しを開ける.

        :param drawer_id: "left", "top", "bottom" のいずれか
        :param amount: None のときは DRAWER_HANDLES の amount を使う
        """
        config = self.DRAWER_HANDLES.get(drawer_id)
        if config is None:
            rospy.logwarn("Unknown drawer id [%s]. Skip opening.", drawer_id)
            return

        x, y, z, yaw, pitch, roll = config["pose"]
        open_amount = config.get("amount", 1.0) if amount is None else amount

        rospy.loginfo(
            "Opening %s (id=%s, amount=%.2f) at handle pose: "
            "x=%.2f, y=%.2f, z=%.2f, yaw=%.1f, pitch=%.1f, roll=%.1f",
            config["name"], drawer_id, open_amount,
            x, y, z, yaw, pitch, roll,
        )

        self.pull_out_trofast(x, y, z, yaw, pitch, roll, amount=open_amount)

    # def push_in_single_drawer(self, drawer_id, amount=1.0):
    #     """
    #     指定した1つの引き出しを押し込む.

    #     :param drawer_id: "left", "top", "bottom" のいずれか
    #     :param amount: 押し込む量（1.0 で“通常どおり”）
    #     """
    #     config = self.DRAWER_HANDLES.get(drawer_id)
    #     if config is None:
    #         rospy.logwarn("Unknown drawer id [%s]. Skip pushing.", drawer_id)
    #         return

    #     x, y, z, yaw, pitch, roll = config["pose"]

    #     rospy.loginfo(
    #         "Pushing %s (id=%s, amount=%.2f) at handle pose: "
    #         "x=%.2f, y=%.2f, z=%.2f, yaw=%.1f, pitch=%.1f, roll=%.1f",
    #         config["name"], drawer_id, amount,
    #         x, y, z, yaw, pitch, roll,
    #     )

    #     self.push_in_trofast(x, y, z, yaw, pitch, roll, amount=amount)

    def push_in_trofast(self, pos_x, pos_y, pos_z, yaw, pitch, roll):
        self.goto_name("stair_like_drawer")
        self.change_pose("grasp_on_table")
        pos_y += self.HAND_PALM_OFFSET

        # 予備動作-押し込む
        whole_body.move_end_effector_pose(
            pos_x, pos_y + self.TROFAST_Y_OFFSET * 1.5, pos_z, yaw, pitch, roll
        )
        gripper.command(0)
        whole_body.move_end_effector_pose(
            pos_x, pos_y + self.TROFAST_Y_OFFSET, pos_z, yaw, pitch, roll
        )
        whole_body.move_end_effector_pose(pos_x, pos_y, pos_z, yaw, pitch, roll)

        self.change_pose("all_neutral")

    def open_all_drawers(self):
        """
        Task1 用の引き出しオープン戦略.

        1. 下2つ（left, bottom）をしっかり外まで出す
        2. 上（top）を開ける（下2つを押し戻さないように注意）
        3. 上だけ少し押し戻して、ギリギリ残る位置までしまう
        """
        rospy.loginfo(
            "Opening drawers for Task1: "
            "bottom two fully, then top, then top slightly pushed in."
        )

        # 1.開ける
        for drawer_id in ("left", "top" ,"bottom"):
            self.open_single_drawer(drawer_id)
        gripper.command(0)
        top_cfg = self.DRAWER_HANDLES["top"]
        tx, ty, tz, tyaw, tpitch, troll = top_cfg["pose"]
        tpitch = 90.0
        self.push_in_trofast(tx, ty, tz+ 0.03, tyaw, tpitch, troll)
        



    def deliver_to_target(self, target_obj, target_person):
        """
        棚で取得したものを人に渡す。
        """
        self.change_pose("look_at_near_floor")
        self.goto_name("shelf")
        self.change_pose("look_at_shelf")

        rospy.loginfo("target_obj: " + target_obj + "  target_person: " + target_person)
        # 物体検出結果から、把持するbboxを決定
        detected_objs = self.get_latest_detection()
        grasp_bbox = self.get_most_graspable_bboxes_by_label(detected_objs.bboxes, target_obj)
        if grasp_bbox is None:
            rospy.logwarn("Cannot find object to grasp. task2b is aborted.")
            return

        # BBoxの3次元座標を取得して、その座標で把持する
        grasp_pos = self.get_grasp_coordinate(grasp_bbox)
        self.change_pose("grasp_on_shelf")
        self.grasp_from_front_side(grasp_pos)
        self.change_pose("all_neutral")

        # target_personの前に持っていく
        self.change_pose("look_at_near_floor")
        # TODO : 左右が不明なので実行してから検討
        if target_person == "right":
            self.goto_name("person_b")
        else:
            self.goto_name("person_a")
        self.change_pose("deliver_to_human")
        rospy.sleep(0.0)
        gripper.command(1)
        self.change_pose("all_neutral")

    
    def _get_intersection_x(self, o: Point, d: Point, tx: float) -> Optional[Point]:
        if abs(d.x) < 1e-9: return None
        t = (tx - o.x) / d.x
        return o + d * t

    def _get_intersection_y(self, o: Point, d: Point, ty: float) -> Optional[Point]:
        if abs(d.y) < 1e-9: return None
        t = (ty - o.y) / d.y
        return o + d * t

    def calculate_gap_segment(self, obstacles: List[Point]) -> List[Point]:
        if len(obstacles) < 2: return []

        max_dist = -1.0
        idx = 0
        for i in range(len(obstacles) - 1):
            d = obstacles[i].dist(obstacles[i+1])
            if d > max_dist:
                max_dist = d
                idx = i
        
        A, B = obstacles[idx], obstacles[idx+1]
        
        M = (A + B) / 2
        vec_line = (B - A).rotate90().normalize()

        # Bounding Box (Xの上限を2.9でキャップ)
        raw_max_x = max(A.x, B.x) + 0.3
        
        min_x = min(A.x, B.x) - 0.3
        max_x = min(raw_max_x, 2.7) # ここでBBox自体を制限
        min_y = min(A.y, B.y) - 0.3
        max_y = max(A.y, B.y) + 0.3

        # BBox境界との交点算出
        points = []
        candidates = [
            (self._get_intersection_x(M, vec_line, min_x), 'x', min_y, max_y),
            (self._get_intersection_x(M, vec_line, max_x), 'x', min_y, max_y),
            (self._get_intersection_y(M, vec_line, min_y), 'y', min_x, max_x),
            (self._get_intersection_y(M, vec_line, max_y), 'y', min_x, max_x)
        ]

        for p, axis, range_min, range_max in candidates:
            if p:
                val = p.y if axis == 'x' else p.x
                if range_min - 1e-5 <= val <= range_max + 1e-5:
                    points.append(p)
        
        unique_points = list(set(points))
        if len(unique_points) < 2: return [M]

        p1, p2 = unique_points[0], unique_points[1]

        # Entry判定: Max X (制限済みの値) または Min Y の辺に近い方
        is_p1_entry = (abs(p1.x - max_x) < 1e-5) or (abs(p1.y - min_y) < 1e-5)
        entry_p, exit_p = (p1, p2) if is_p1_entry else (p2, p1)

        return [entry_p, M, exit_p]
    
    def execute_avoid_blocks(self):
        
        # blockを避ける
        detected_objs = self.get_latest_detection()
        bboxes = detected_objs.bboxes
        pos_bboxes = [self.get_grasp_coordinate(bbox) for bbox in bboxes]

        eps = 0.1
        distinct_pos_bboxes = []
        for bbox in pos_bboxes:
            bbox = Point(bbox.x, bbox.y)
            for other_bbox in distinct_pos_bboxes:
                if bbox.dist(other_bbox) <= eps:
                    break
            else:
                distinct_pos_bboxes.append(bbox)
        
        if len(distinct_pos_bboxes) != 2:
            print("! : bbox")

        distinct_pos_bboxes.sort()

        wall_mid = Point(2.1, 2.1)
        wall_low = Point(2.9, distinct_pos_bboxes[-1].y)
        
        obstacles = [wall_mid] + distinct_pos_bboxes + [wall_low]

        route = self.calculate_gap_segment(obstacles)
        
        for p in route:
            self.goto_pos([p.x, p.y, 90])
    
    # def execute_avoid_blocks(self):
    #     # blockを避ける
    #     detected_objs = self.get_latest_detection()
    #     bboxes = detected_objs.bboxes
    #     pos_bboxes = [self.get_grasp_coordinate(bbox) for bbox in bboxes]

    #     # assert len(pos_bboxes) == 2
    #     print(pos_bboxes)
    #     from math import sqrt

    #     def dis(f, g):
    #         return sqrt((f.x - g.x) ** 2 + (f.y - g.y) ** 2)

    #     eps = 0.1
    #     new_pos_bboxes = []
    #     for i in range(len(pos_bboxes)):
    #         for j in range(i):
    #             if dis(pos_bboxes[i], pos_bboxes[j]) <= eps:
    #                 break
    #         else:
    #             new_pos_bboxes.append(pos_bboxes[i])
    #     # 本来なら 2 つしか検出しないはず

    #     px, py = new_pos_bboxes[0].x, new_pos_bboxes[0].y
    #     qx, qy = new_pos_bboxes[1].x, new_pos_bboxes[1].y

    #     mx = (px + qx) / 2
    #     my = (py + qy) / 2

    #     dx = -(qy - py)
    #     dy = qx - px

    #     sy = my - 0.3
    #     ty = my + 0.3
    #     sx = mx + (sy - my) * dx / dy
    #     tx = mx + (ty - my) * dx / dy
    #     print("sx, sy : ", sx, sy)
    #     print("tx, ty : ", tx, ty)
        
    #     self.goto_pos([sx, sy, 90])
    #     self.goto_pos([tx, ty, 90])

    # def execute_avoid_blocks(self):
    #     # blockを避ける
    #     for i in range(3):
    #         detected_objs = self.get_latest_detection()
    #         bboxes = detected_objs.bboxes
    #         pos_bboxes = [self.get_grasp_coordinate(bbox) for bbox in bboxes]
    #         waypoint = self.select_next_waypoint(i, pos_bboxes)
    #         # TODO メッセージを確認するためコメントアウトを外す
    #         # rospy.loginfo(waypoint)
    #         self.goto_pos(waypoint)

    # def select_next_waypoint(self, current_stp, pos_bboxes):
    #     """
    #     waypoints から近い場所にあるものを除外し、最適なwaypointを返す。
    #     x座標を原点に近い方からxa,xb,xcに定義する。bboxを判断基準として移動先を決定する(デフォルトは0.45間隔)
    #     pos_bboxesは get_grasp_coordinate() 済みであること
    #     """
    #     interval = 0.45
    #     pos_xa = 1.7
    #     pos_xb = pos_xa + interval
    #     pos_xc = pos_xb + interval

    #     # xa配列はcurrent_stpに関係している
    #     waypoints = {"xa": [ [pos_xa, 2.5, 45],[pos_xa, 2.9, 45],[pos_xa, 3.3, 90] ], "xb": [ [pos_xb, 2.5, 90], [pos_xb, 2.9, 90], [pos_xb, 3.3, 90] ],
    #         "xc": [ [pos_xc, 2.5, 135],   [pos_xc, 2.9, 135],  [pos_xc, 3.3, 90 ]]
    #     }

    #     # posがxa,xb,xcのラインに近い場合は候補から削除
    #     is_to_xa = True
    #     is_to_xb = True
    #     is_to_xc = True
    #     for bbox in pos_bboxes:
    #         pos_x = bbox.x
    #         # TODO デバッグ時にコメントアウトを外す
    #         # rospy.loginfo("detected object obj.x = {:.2f}".format(bbox.x))

    #         # NOTE Hint:ｙ座標次第で無視してよいオブジェクトもある。
    #         if pos_x < pos_xa + (interval/2):
    #             is_to_xa = False
    #             # rospy.loginfo("is_to_xa=False")
    #             continue
    #         elif pos_x < pos_xb + (interval/2):
    #             is_to_xb = False
    #             # rospy.loginfo("is_to_xb=False")
    #             continue
    #         elif pos_x < pos_xc + (interval/2):
    #             is_to_xc = False
    #             # rospy.loginfo("is_to_xc=False")
    #             continue

    #     x_line = None   # xa,xb,xcいずれかのリストが入る
    #     # NOTE 優先的にxcに移動する
    #     if is_to_xc:
    #         x_line = waypoints["xc"]
    #         rospy.loginfo("select next waypoint_xc")
    #     elif is_to_xb:
    #         x_line = waypoints["xb"]
    #         rospy.loginfo("select next waypoint_xb")
    #     elif is_to_xa:
    #         x_line = waypoints["xa"]
    #         rospy.loginfo("select next waypoint_xa")
    #     else:
    #         # a,b,cいずれにも移動できない場合
    #         x_line = waypoints["xb"]
    #         rospy.loginfo("select default waypoint")

    #     return x_line[current_stp]
    
    def _get_category_for_label(self, label):
        """
        1. ORIENTATION_LABELS に含まれていれば、最優先で "orientation"
        2. LABEL_TO_CATEGORY にあれば、その値（"food" など）を返す
        3. それ以外は "default"
        """
        if label in self.ORIENTATION_LABELS:
            return "orientation"

        category = self.LABEL_TO_CATEGORY.get(label)
        if category is None:
            rospy.logwarn(
                "Unknown label [%s]. Use 'default' category.", label
            )
            return "default"

        return category
    
    def _get_place_and_pose_for_label(self, label):
        """
        物体ラベルから片付け先の place / pose を決めるヘルパ.
        """
        category = self._get_category_for_label(label)
        if category == "food":
            if self.food_count % 2 == 0:
                dest = ("tray_a_place", "put_on_tray")
            else:
                dest = ("tray_b_place", "put_on_tray") # coordinates.jsonにtray_b_placeが必要
            self.food_count += 1
        else:
            dest = self.CATEGORY_TO_PLACE_AND_POSE.get(
                category,
                self.CATEGORY_TO_PLACE_AND_POSE["default"],
            )

        place, pose_name = dest

        # coordinates.json に存在しない place を指定していたら、安全のため Bin B へ
        if place not in self.coordinates["positions"]:
            rospy.logwarn(
                "Place [%s] for label [%s] is not defined in coordinates.json. "
                "Fallback to 'default' (bin_b_place).",
                place,
                label,
            )
            place, pose_name = self.CATEGORY_TO_PLACE_AND_POSE["default"]

        return place, pose_name
  
    def execute_task1(self):
        """task1を実行する"""
        rospy.loginfo("#### start Task 1 ####")
        self.open_all_drawers()

        hsr_position = [
            ("tall_table", "look_at_tall_table"),
            ("long_table_r", "look_at_near_floor"),
            ("long_table_r", "look_at_long_table"),
        ]

        for plc, pose in hsr_position:
            for _ in range(self.DETECT_CNT):
                # 移動と視線指示
                self.goto_name(plc)
                self.change_pose(pose)
                gripper.command(0)

                # 把持対象の有無チェック
                detected_objs = self.get_latest_detection()
                graspable_obj = self.get_most_graspable_obj(detected_objs.bboxes)

                if graspable_obj is None:
                    rospy.loginfo(
                        "No graspable object found at [%s]. Move to next position.",
                        plc,
                    )
                    break  # or continue

                label = graspable_obj["label"]
                grasp_bbox = graspable_obj["bbox"]
                rospy.loginfo("grasp the %s", label)

                # 把持対象がある場合は把持関数実施
                grasp_pos = self.get_grasp_coordinate(grasp_bbox)
                if grasp_pos is None:
                    rospy.logwarn(
                        "Failed to get grasp coordinate for [%s]. Skip.", label
                    )
                    continue

                self.change_pose("grasp_on_table")
                success = self.exec_graspable_method(grasp_pos, label)
                self.change_pose("all_neutral")

                if not success:
                    rospy.logwarn("Grasp failed for [%s]. Skip.", label)
                    continue

                # 片付け先の決定
                place, pose_name = self._get_place_and_pose_for_label(label)
                rospy.loginfo(
                    "placing [%s] to [%s] with pose [%s]",
                    label,
                    place,
                    pose_name,
                )
                self.put_in_place(place, pose_name, label)

        rospy.loginfo("Task 1 completed.")


    def execute_task2a(self):
        """
        task2aを実行する
        """
        rospy.loginfo("#### start Task 2a ####")
        self.change_pose("look_at_near_floor")
        gripper.command(0)
        self.change_pose("look_at_near_floor")
        self.goto_name("standby_2a")

        # 落ちているブロックを避けて移動
        self.execute_avoid_blocks()

        self.goto_name("go_throw_2a")
        whole_body.move_to_go()

    def execute_task2b(self):
        """
        task2bを実行する
        """
        rospy.loginfo("#### start Task 2b ####")

        # 命令文を取得
        if self.instruction_list:
            latest_instruction = self.instruction_list[-1]
            rospy.loginfo("recieved instruction: %s", latest_instruction)
        else:
            rospy.logwarn("instruction_list is None")
            return
        
        # 命令内容を解釈
        target_obj, target_person = self.extract_target_obj_and_person(latest_instruction)

        # 指定したオブジェクトを指定した配達先へ
        if target_obj and target_person:
            self.deliver_to_target(target_obj, target_person)

    def run(self):
        """
        全てのタスクを実行する
        """
        self.change_pose("all_neutral")
        self.execute_task1()
        self.execute_task2a()
        self.execute_task2b()


def main():
    """
    WRS環境内でタスクを実行するためのメインノードを起動する
    """
    rospy.init_node('main_controller')
    try:
        ctrl = WrsMainController()
        rospy.loginfo("node initialized [%s]", rospy.get_name())

        # タスクの実行モードを確認する
        if rospy.get_param("~test_mode", default=False) is True:
            rospy.loginfo("#### start with TEST mode. ####")
            ctrl.check_positions()
        else:
            rospy.loginfo("#### start with NORMAL mode. ####")
            ctrl.run()

    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
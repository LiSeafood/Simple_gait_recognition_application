import os
import torch
import numpy as np
# import json
import glob
import time
import cv2
# import hashlib
from ultralytics import YOLO
from datetime import datetime
from model.initialization import initialization
# from model.model import Model  # 确保导入自定义Model类
from config import conf  # 导入配置文件
from typing import Union, List
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# from pretreatment import cut_img
from pretreatment2 import cut
# from baidu import BaiduAPI

# 初始化必须参数
os.environ["CUDA_VISIBLE_DEVICES"] = conf["CUDA_VISIBLE_DEVICES"]


# 加载单个数据
class Custom_Loader(Dataset):
    def __init__(
        self,
        input_source: Union[str, List[Image.Image]],  # 接受路径或图像列表
        img_size=(64, 64),
    ):
        self.supported_formats = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"]
        if isinstance(input_source, str):  # 输入是路径，加载这路径文件夹中的图片列表
            self.img_paths = []
            for fmt in self.supported_formats:  # 遍历所有支持的格式
                self.img_paths.extend(glob.glob(os.path.join(input_source, fmt)))
            if not self.img_paths:
                raise ValueError("没有找到支持的图像文件")
            self.img_paths = sorted(self.img_paths)  # 按文件名排序
            self.is_path = True
        else:  # 输入为NumPy数组或PIL Image列表
            self.img_list = [
                Image.fromarray(img) if isinstance(img, np.ndarray) else img
                for img in input_source
            ]
            self.is_path = False

        self.transform = transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.CenterCrop((64, 44)),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.squeeze(0)),
            ]
        )

    def __getitem__(self, idx):
        if self.is_path:
            frames = [self.transform(Image.open(p)) for p in self.img_paths]
        else:
            frames = [self.transform(img) for img in self.img_list]
        return torch.stack(frames)

    def __len__(self):
        return 1  # 将输入数据视为一个步态序列样本


class Process:
    def __init__(self, feat_dir=r"dataset\try", target_frames=60, frame_step=1):
        # self.boject = BaiduAPI()
        self.feat_dir = feat_dir
        os.makedirs(self.feat_dir,exist_ok=True)
        self.gait_model = None
        self.seg_model = YOLO("yolo11n-seg.pt")
        self.target_frames = target_frames  # 目标帧数
        self.frame_step=frame_step  # 每隔多少帧保存一帧
        # self.duration = target_duration  # 目标时长（秒）

    def get_gait_model(self):
        """加载gaitset模型"""
        org = os.getcwd()  # 保存当前工作目录
        self.gait_model = initialization(conf)[0]
        print("Loading the model of iteration %d..." % 64000)
        self.gait_model.load(64000)
        self.gait_model.encoder.eval()  # 设置为评估模式
        print("模型加载完成，设备状态：", end="")
        print(next(self.gait_model.encoder.parameters()).device)  # 应输出cuda:0
        os.chdir(org)  # 因为我不敢改官方的原始代码，所以通过这种方式恢复当前工作目录

    def get_features(self, imgs):
        """使用模型推理输入图像的特征"""
        if self.gait_model is None:
            print("模型尚未加载，现在加载模型")
            self.get_gait_model()

        # 1. 加载数据
        dataset = Custom_Loader(imgs)
        dataloader = DataLoader(dataset, batch_size=len(dataset))
        batch = next(iter(dataloader))
        print(f"输入张量形状：{batch.shape}")
        # batch_frame = torch.tensor([[len(os.listdir(img_dir))]], dtype=torch.int32).cuda()
        # 在进行测试和推理时似乎不需要用到batch_frame
        batch_frame = None
        with torch.no_grad():
            features, _ = self.gait_model.encoder(batch.cuda(), batch_frame)

        return features.view(1, -1).cpu().numpy()

    def humanseg(self,img,prin=False):
        """调用Yolo11seg进行人像分割"""
        results = self.seg_model.predict(
            img,
            classes=0,
            imgsz=1280,  # 提高输入分辨率增强细节
            verbose=prin,  # 是否打印推理过程
        )
        masks = results[0].masks.data.cpu().numpy()  # 原始掩码(1,H,W)
        masks = (masks > 0.5).astype(np.uint8) * 255  # 二值化
        masks = cv2.resize(
            masks[0], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        )  # 恢复原图尺寸
        return masks

    def vedio_process(self, video_path, name=None, save=False, prin=False):
        """处理输入的视频路径，输出可供模型推理的帧, prin代表是否输出处理过程"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: 无法打开视频文件")
            exit(1)

        # 获取视频的基本信息
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        duration = frame_count / fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # frame_step = int((fps * target_duration) / self.target_frames)
        print(f"当前视频：{video_path}，宽度: {width}，高度: {height}，FPS: {fps}")
        print(f"时长: {duration:.2f}秒，总帧数: {frame_count}，保存间隔: {self.frame_step}")

        # 对视频进行处理
        saved_count = 0
        frames = []  # 用于存储提取的帧
        if save:
            # seg_dir = os.path.join(self.feat_dir, name+"frames")
            # seg_dir = os.path.join(seg_dir, "seg")# 这个是用来装人像分割的结果
            save_dir = os.path.join(self.feat_dir, name + "frames")
            save_dir = os.path.join(save_dir, "pre")  # 这个是用来装预处理好的图像
            # os.makedirs(seg_dir, exist_ok=True)
            os.makedirs(save_dir, exist_ok=True)
        for count in range(0, frame_count, self.frame_step):
            # start_time = time.time()
            cap.set(cv2.CAP_PROP_POS_FRAMES, count)
            ret, frame = cap.read()
            if not ret:
                break

            frame_name = f"frame_{count:04d}.png"
            # seg_img = self.boject.profile_seg(frame, prin)  # 调用百度API进行人像分割
            seg_img= self.humanseg(frame, prin)  # 调用yolo11进行人像分割
            # if save:
            #     # cv2.imwrite(os.path.join(seg_dir, frame_name), seg_img)
            #     cv2.imencode(".jpg", seg_img)[1].tofile(os.path.join(seg_dir, frame_name))
            pre_img, flag = cut(seg_img) # 裁成人像在中央的正方形
            if pre_img is not None and not flag:
                if save:
                    # cv2.imwrite(os.path.join(save_dir, frame_name), pre_img)
                    cv2.imencode(".png", pre_img)[1].tofile(os.path.join(save_dir, frame_name))
                pre_img = cv2.resize(pre_img, (64, 64), interpolation=cv2.INTER_LINEAR)
                frames.append(pre_img)
                saved_count += 1
            else:
                print(f"第{count}帧裁剪失败，跳过")
            if saved_count == self.target_frames:  # 提取目标帧数后停止
                break
            # end_time = time.time()
            # elapsed_time = end_time - start_time
            # if elapsed_time < 0.5:  # 确保每次调用间隔≥0.5秒（百度api QPS为2）
            #     time.sleep(0.5 - elapsed_time)
        cap.release()
        return frames

    def get_id(self, name):
        """返回可用ID（如01, 02,...）"""
        existing_ids = set()
        for filename in os.listdir(self.feat_dir):
            if filename.endswith("frames"):
                continue
            id_part, user_name = filename.split("_")
            if (user_name == name and id_part.isdigit()):  # 如果这个人已经注册过了，返回他的ID
                return id_part
            existing_ids.add(int(id_part))  # 否则 返回现有最大id的下一个id
        return f"{max(existing_ids) + 1:02d}" if existing_ids else "01"

    def save_feature(self, feature, name):
        """输入特征和用户名，自动获取id并保存特征"""
        user_id = self.get_id(name)
        dirname = os.path.join(self.feat_dir, f"{user_id}_{name}")
        if not os.path.exists(dirname):  # 没注册过的人，创建目录
            os.makedirs(dirname)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        next_id = len(os.listdir(dirname)) + 1
        filename = os.path.join(dirname, f"feature{next_id}_{timestamp}.npy")
        np.save(filename, feature)  # 正式保存

    def load_feature(self):
        """加载已有特征，返回特征列表"""
        if not os.path.exists(self.feat_dir):
            print("特征目录不存在")
            return
        features = []
        for dirname in os.listdir(self.feat_dir):
            if dirname.endswith("frames"):
                continue
            user_id, user_name = dirname.split("_")
            for feature in os.listdir(os.path.join(self.feat_dir, dirname)):
                if feature.endswith(".npy"):
                    feature_path = os.path.join(self.feat_dir, dirname, feature)
                    feature = np.load(feature_path)
                    features.append((feature, user_id, user_name))
        return features

    def compare_features(self, feat1, top_k=5):
        """将输入特征与注册集特征进行比较输出最相似的特征"""
        features = self.load_feature()
        if not features:
            return "没有已注册的特征文件"

        dist = []
        for feat2, user_id, user_name in features:
            dist.append((np.linalg.norm(feat1 - feat2, axis=1), user_id, user_name))
        dist.sort(key=lambda x: x[0])  # 按特征距离排序
        top_match = [
            (user_id, user_name)
            for _, user_id, user_name in dist[: min(top_k, len(dist))]
        ]
        return top_match


if __name__ == "__main__":
    p = Process(feat_dir=r"dataset\try")
    frames = p.vedio_process(
        r"dataset\try\孙桐侧.mp4", name="孙桐", save=True, prin=True
    )

    features = p.get_features(frames)
    p.save_feature(features, "孙桐")

import gradio as gr
from infer import Process
import time

# 全局变量，用于存储初始化的 Process 对象
p = None
initialized = False  # 标记是否已初始化


def init_model(feat_dir, target_frames, frame_step):
    """初始化 Process 模型"""
    global p, initialized
    if not feat_dir or not target_frames or not frame_step:
        return "请填写工作地址、目标帧数和取帧间隔！"
    try:
        target_frames = int(target_frames)
        frame_step = int(frame_step)
    except ValueError:
        return "目标帧数和取帧间隔必须是整数！"

    p = Process(feat_dir=feat_dir, target_frames=target_frames, frame_step=frame_step)
    p.get_gait_model()
    initialized = True
    return "模型初始化成功！现在可以进行步态注册或匹配。"


def register_gait(video_path, user_name, save_frames, print_process):
    """记录视频步态到注册集"""
    global p, initialized
    if not initialized:
        return "请先初始化模型！"
    if not video_path or not user_name:
        return "请上传视频并输入用户名！"
    st=time.time()
    frames = p.vedio_process(
        video_path, name=user_name, save=save_frames, prin=print_process
    )
    if not frames:
        return "视频处理失败，请检查视频格式或内容！"
    features = p.get_features(frames)
    p.save_feature(features, user_name)
    et=time.time()
    duration=et-st
    return f"用户 {user_name} 的步态数据已注册成功！{'（视频帧已保存）' if save_frames else ''} 耗时: {duration} "


def match_gait(video_path, print_process):
    """匹配输入视频与注册集步态"""
    global p, initialized
    if not initialized:
        return "请先初始化模型！"
    if not video_path:
        return "请上传视频！"
    st=time.time()
    frames = p.vedio_process(video_path, prin=print_process)
    if not frames:
        return "视频处理失败，请检查视频格式或内容！"
    features = p.get_features(frames)
    dist = p.compare_features(features)
    if isinstance(dist,str):
        return dist
    et=time.time()
    duration=et-st
    return f"匹配结果: {dist[0][0]} - {dist[0][1]} 耗时：{duration} "


# 创建界面
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""<h1 style="text-align: center">步态识别系统</h1>""")

    with gr.Row():
        with gr.Column(scale=2):  # 左侧区域放大比例
            video_input = gr.Video(
                sources=["upload"], label="上传步态视频", format="mp4", interactive=True
            )
            with gr.Row():  # 将两个复选框放在一行
                save_checkbox = gr.Checkbox(
                    label="保存处理后的视频帧",
                    value=False,
                    info="勾选后将保存处理后的帧到本地",
                )
                print_checkbox = gr.Checkbox(
                    label="在终端打印处理过程",
                    value=False,
                    info="勾选后将在终端显示处理进度",
                )

        with gr.Column(scale=1):  # 右侧区域
            # 新增的模型初始化部分
            with gr.Accordion("模型设置", open=True):
                feat_dir = gr.Textbox(
                    label="特征保存地址",
                    placeholder="例如: feats",
                    value=r"feats",
                    interactive=True,
                )
                target_frames = gr.Textbox(
                    label="提取帧数",
                    placeholder="例如: 60",
                    value="60",
                    interactive=True,
                )
                frame_step = gr.Textbox(
                    label="取帧间隔", placeholder="例如: 1", value="1", interactive=True
                )
                init_btn = gr.Button("初始化模型", variant="primary")
                init_output = gr.Textbox(
                    label="初始化状态",
                    placeholder="请先初始化模型...",
                    interactive=False,
                )

            user_name = gr.Textbox(
                label="用户名", placeholder="仅注册时需要填写", interactive=True
            )

            with gr.Row():
                register_btn = gr.Button("记录到注册集", variant="primary")
                match_btn = gr.Button("匹配步态数据", variant="secondary")
            output = gr.Textbox(
                label="处理结果",
                placeholder="操作结果将显示在这里...",
                interactive=False,
                lines=3,
            )

    # 绑定按钮事件
    init_btn.click(
        fn=init_model,
        inputs=[feat_dir, target_frames, frame_step],
        outputs=init_output,
    )
    register_btn.click(
        fn=register_gait,
        inputs=[video_input, user_name, save_checkbox, print_checkbox],
        outputs=output,
    )
    match_btn.click(
        fn=match_gait,
        inputs=[video_input, print_checkbox],
        outputs=output,
    )

demo.launch()

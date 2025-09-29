import tensorflow as tf
import numpy as np
import cv2  # OpenCV for image processing

# --- 1. 定义常量 (必须和训练时保持一致) ---
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
# 模型的类别标签 (顺序很重要，必须和训练时TensorFlow自动识别的顺序一致)
# 你可以从训练脚本的输出中复制这个列表
CLASS_NAMES = ['Hole01_white_bump_and_black_circle', 'PR BURN 1', 'PR BURN 2', 'Pattern Fail_1',
               'Poly02_fiber_filaments', 'Poly03_black_irregular_with_filaments', 'S3 si residue', 'S4_FALSE',
               'S4_FATF201', 'S4_Partc01_clear_small_black_dot', 'S4_PatF102_large_pit', 'S4_PatF102_white_bar_break',
               'S4_PatF103_T_shape_notch', 'S4_PatF202_small_pit', 'S4_Sir01_blurry_dark_circle',
               'S4_Sir02_blurry_light_circle', 'S4_si_residue_clear_white_irregular', 'S4_water01_clear_oval_pattern',
               'Scratch', 'Si residue', 'gold_line_dark_gray_pattern', 'hole_only_black_circle', 'peeling', 'polymer 1']

# --- 2. 加载训练好的模型 ---
print("正在加载模型...")
model = tf.keras.models.load_model('semiconductor_bin_classifier_model.keras')
print("模型加载成功！")

# --- 3. 准备要预测的图片 ---
# ###############################################################

image_path = "C:/Users/bo.wei/PycharmProjects/0928AI/downloaded_data_multithreaded/S4_water01/BE0057_05_40101_S4_ET_AOI_42.png"# <--- !!! 修改这里 !!!


def preprocess_image(path):
    """加载并预处理单张图片以符合模型输入要求"""
    # 使用OpenCV读取图片，它能更好地处理各种路径和格式
    img = cv2.imread(path)
    if img is None:
        print(f"错误：无法读取图片, 请检查路径是否正确: {path}")
        return None

    # 将图片从BGR(OpenCV默认)转换为RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 调整图片尺寸
    img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))

    # 将图片转换为浮点数类型，并增加一个批次维度 (模型期望的输入形状是 [1, 224, 224, 3])
    img_array = tf.expand_dims(img, 0)  # Create a batch

    return img_array


# --- 4. 进行预测 ---
print(f"准备预测图片: {image_path}")
image_to_predict = preprocess_image(image_path)

if image_to_predict is not None:
    predictions = model.predict(image_to_predict)

    # 直接从模型的原始输出中获取分数
    score = predictions[0]

    # --- 5. 解读并打印结果 ---
    predicted_class = CLASS_NAMES[np.argmax(score)]
    confidence = 100 * np.max(score)

    print("\n--- 预测结果 ---")
    print(f"这张图片最可能属于: 【{predicted_class}】")
    print(f"置信度: {confidence:.2f}%")

    # (可选) 打印每个类别的具体置信度
    print("\n--- 各类别置信度详情 ---")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name:<40}: {predictions[0][i] * 100:.2f}%")

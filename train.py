import tensorflow as tf
import pathlib

# --- 1. 定义常量 ---


# 告诉 pathlib.Path 将字符串路径正确编码为适合操作系统的格式
data_path_str = 'data'
DATA_DIR = pathlib.Path(data_path_str) # 数据集路径，指向你刚刚创建的data文件夹
IMAGE_WIDTH = 224                # 所有图片统一调整到的宽度
IMAGE_HEIGHT = 224               # 所有图片统一调整到的高度
BATCH_SIZE = 32                  # 每次喂给模型多少张图片进行训练

# --- 2. 加载数据集 ---
# TensorFlow会自动从文件夹名推断出标签 (BIN_A, BIN_B, ...)
# 它还会帮我们把数据集分为训练集和验证集 (80% 训练, 20% 验证)
print("正在加载训练数据集...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123, # 随机种子，保证每次划分结果一致
    image_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE
)

print("正在加载验证数据集...")
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE
)

# --- 3. 查看数据集信息 ---
class_names = train_dataset.class_names
print("识别到的BIN类别:", class_names)
num_classes = len(class_names)

# --- 4. 配置数据集以提高性能 ---
# 使用缓存和预取来加速数据加载
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

print("数据准备完成！")

# (后续的模型构建和训练代码将加在这里...)

# (这是接在我们之前数据准备代码的后面)

# --- 5. 数据增强 ---
# 创建一个数据增强层，在模型训练时随机对图片进行翻转和旋转
# 这可以增加数据的多样性，让模型学习得更扎实，防止过拟合
data_augmentation = tf.keras.Sequential(
  [
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
  ]
)

# --- 6. 构建模型 ---
# 使用迁移学习，加载预训练的MobileNetV2模型
# include_top=False 表示我们不要它原来的分类头（原来是分1000种物体），我们要换成我们自己的
base_model = tf.keras.applications.MobileNetV2(input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
                                               include_top=False,
                                               weights='imagenet')

# 冻结预训练模型的权重，在初始训练阶段我们不更新它们
base_model.trainable = False

# 构建我们自己的模型
# 输入 -> 数据增强 -> MobileNetV2基础模型 -> 平均池化 -> 我们自己的分类输出层
inputs = tf.keras.Input(shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x) # MobileNetV2需要的特定预处理
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x) # 防止过拟合
outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x) # 输出层的神经元数量等于我们的BIN类别数量

model = tf.keras.Model(inputs, outputs)

# --- 7. 编译模型 ---
# 我们需要告诉模型用什么优化器、什么损失函数、以及我们关心什么评估指标
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

# 打印模型结构
model.summary()

print("模型构建完成！")

# --- 8. 训练模型 ---
EPOCHS = 10  # 初始训练轮数，可以根据效果调整

print("开始训练模型...")
history = model.fit(
  train_dataset,
  validation_data=validation_dataset,
  epochs=EPOCHS
)
print("模型训练完成！")

# --- 9. 保存模型 ---
# 将训练好的模型保存到文件，以便后续直接使用
model.save('semiconductor_bin_classifier_model.keras')
print("模型已保存为 semiconductor_bin_classifier_model.keras")

# --- 10. 可视化训练结果 ---
import matplotlib.pyplot as plt

acc = history.history['accuracy']
val_acc = history.history['val_accuracy'] # <--- 已修正
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(EPOCHS)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()
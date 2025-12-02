import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# --- 数据加载与预处理 (使用 tfds) ---

# 1. 定义常量
BATCH_SIZE = 32
IMG_SIZE = (224, 224)  # MobileNetV2 的默认输入尺寸
AUTOTUNE = tf.data.AUTOTUNE

# 2. 使用 tfds 下载并加载数据集
#    split 参数将数据集分为 80% 训练集和 20% 测试集
#    as_supervised=True 返回 (image, label) 对
(ds_train, ds_test), ds_info = tfds.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:]'],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)

# 打印数据集信息
print(f"类别: {ds_info.features['label'].names}")
print(f"训练集样本数: {ds_info.splits['train[:80%]'].num_examples}")
print(f"测试集样本数: {ds_info.splits['train[80%:]'].num_examples}")

# 3. 定义数据预处理函数
def preprocess_fn(image, label):
    """
    将图片调整到指定大小并归一化。
    """
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0  # 归一化到 [0, 1]
    return image, label

# 4. 定义数据增强函数 (在模型内部使用)
data_augmentation = keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

# 5. 配置数据集流水线
def configure_dataset(ds, is_training=True):
    # 应用预处理
    ds = ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
    
    if is_training:
        # 训练集需要打乱和重复
        ds = ds.shuffle(buffer_size=1000)
        ds = ds.repeat() # 让数据集无限重复，配合 steps_per_epoch
    
    # 批处理和预取
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(buffer_size=AUTOTUNE)
    
    return ds

# 应用配置
train_dataset = configure_dataset(ds_train, is_training=True)
validation_dataset = configure_dataset(ds_test, is_training=False)

# --- 模型构建、训练与评估 ---

def create_model():
    # 加载预训练的 MobileNetV2 模型
    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,  # 不包含顶层分类器
        weights='imagenet' # 使用在 ImageNet 上预训练的权重
    )
    
    # 冻结基础模型
    base_model.trainable = False
    
    # 构建完整模型
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # 数据增强作为模型的一部分
    x = data_augmentation(inputs)
    
    # 特征提取
    x = base_model(x, training=False) # training=False 禁用 BatchNorm 的更新
    
    # 自定义分类头
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x) # 二分类，使用 sigmoid
    
    model = keras.Model(inputs, outputs)
    
    # 编译模型
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy', # 二分类交叉熵
        metrics=['accuracy']
    )
    
    return model, base_model

def train_model():
    print("创建基于 MobileNetV2 的模型...")
    model, base_model = create_model()
    
    print("\n模型结构:")
    model.summary()
    
    # 定义回调函数
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-7
    )
    
    # 计算每个 epoch 的步数
    steps_per_epoch = ds_info.splits['train[:80%]'].num_examples // BATCH_SIZE
    validation_steps = ds_info.splits['train[80%:]'].num_examples // BATCH_SIZE
    
    # 训练模型 (冻结基础模型)
    print("\n开始训练模型 (冻结基础模型)...")
    epochs = 10
    history = model.fit(
        train_dataset,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=validation_dataset,
        validation_steps=validation_steps,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # 评估模型
    print("\n评估冻结模型...")
    loss, accuracy = model.evaluate(validation_dataset, steps=validation_steps, verbose=0)
    print(f"冻结模型 - 验证损失: {loss:.4f}, 验证准确率: {accuracy:.4f}")
    
    # --- 模型微调 ---
    
    print("\n开始微调模型...")
    # 解冻基础模型的顶部几层
    base_model.trainable = True
    
    # 选择要解冻的层数
    fine_tune_at = 100  # 可以尝试不同的值，例如 50, 100, 150
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    print("\n微调阶段的模型结构:")
    model.summary()
    
    # 使用更小的学习率重新编译
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5), # 比之前小 10 倍
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # 继续训练 (微调)
    fine_tune_epochs = 10
    total_epochs = epochs + fine_tune_epochs
    
    print("\n开始微调训练...")
    history_fine = model.fit(
        train_dataset,
        epochs=total_epochs,
        initial_epoch=history.epoch[-1], # 从之前的 epoch 继续
        steps_per_epoch=steps_per_epoch,
        validation_data=validation_dataset,
        validation_steps=validation_steps,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # 评估微调后的模型
    print("\n评估微调后的模型...")
    loss, accuracy = model.evaluate(validation_dataset, steps=validation_steps, verbose=0)
    print(f"微调后模型 - 验证损失: {loss:.4f}, 验证准确率: {accuracy:.4f}")
    
    # 保存最终模型
    model.save('cat_dog_classifier_tfds.h5')
    print("\n微调后的模型已保存为 'cat_dog_classifier_tfds.h5'")
    
    return model, history, history_fine

def plot_history(history, history_fine):
    """绘制训练与验证的准确率和损失曲线"""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    # 合并微调的历史
    acc += history_fine.history['accuracy']
    val_acc += history_fine.history['val_accuracy']
    loss += history_fine.history['loss']
    val_loss += history_fine.history['val_loss']

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='训练准确率')
    plt.plot(val_acc, label='验证准确率')
    plt.axvline(len(history.epoch), color='k', linestyle='--', label='开始微调')
    plt.legend(loc='lower right')
    plt.title('训练与验证准确率')

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='训练损失')
    plt.plot(val_loss, label='验证损失')
    plt.axvline(len(history.epoch), color='k', linestyle='--')
    plt.legend(loc='upper right')
    plt.title('训练与验证损失')
    
    plt.savefig('training_history.png')
    plt.show()

if __name__ == "__main__":
    trained_model, history, history_fine = train_model()
    plot_history(history, history_fine)
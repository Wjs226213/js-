import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

IMG_SIZE = (224, 224)

# 创建使用MobileNetV2的迁移学习模型
def create_model():
    # 加载预训练的MobileNetV2模型，不包含顶层
    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet'  # 使用在ImageNet上预训练的权重
    )
    
    # 冻结预训练模型的权重
    base_model.trainable = False
    
    # 创建新的模型
    model = keras.Sequential([
        # 预训练的MobileNetV2作为特征提取器
        base_model,
        
        # 添加自定义分类层
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(2, activation='softmax')  # 二分类，猫和狗
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),  # 使用较小的学习率
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# 创建模型
model = create_model()

# 生成一些虚拟输入来初始化模型
dummy_input = np.random.random((1, 224, 224, 3))
_ = model(dummy_input)  # 通过一次前向传播来初始化模型

print("基于MobileNetV2的猫狗分类模型架构:")
model.summary()

# 保存模型
model.save('cat_dog_classifier.h5')
print("\n基于MobileNetV2的预训练模型已保存为 cat_dog_classifier.h5")
print("此模型使用了在ImageNet上预训练的MobileNetV2作为特征提取器")
print("在实际应用中，您可以在真实数据上进行微调以获得更好的性能")
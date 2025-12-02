from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow import keras
from PIL import Image
import io

app = Flask(__name__)

# 配置
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 确保上传目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# 预处理图像函数
def preprocess_image(image_path):
    img = Image.open(image_path)
    img = img.convert('RGB')  # 确保是RGB格式
    img = img.resize((224, 224))  # 调整大小以匹配MobileNetV2模型输入
    img_array = np.array(img)
    img_array = img_array.astype('float32') 
    # MobileNetV2需要特定的预处理
    img_array = keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)  # 添加批次维度
    return img_array

# 加载模型
model = None

def load_trained_model():
    global model
    try:
        model = keras.models.load_model('cat_dog_classifier.h5')
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请先运行 model_train.py 训练并保存模型")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': '没有文件被上传'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # 预处理图像
        processed_image = preprocess_image(file_path)
        
        # 进行预测
        if model is not None:
            prediction = model.predict(processed_image)
            # 对于softmax输出，prediction是一个包含两个值的数组 [cat_prob, dog_prob]
            cat_prob = float(prediction[0][0])
            dog_prob = float(prediction[0][1])
            
            # 确定预测结果
            if dog_prob > cat_prob:
                result = "狗"
                confidence = dog_prob * 100
            else:
                result = "猫"
                confidence = cat_prob * 100
            
            # 删除上传的临时文件
            os.remove(file_path)
            
            return jsonify({
                'prediction': result,
                'confidence': round(confidence, 2),
                'cat_probability': round(cat_prob, 4),
                'dog_probability': round(dog_prob, 4)
            })
        else:
            return jsonify({'error': '模型未加载，请先训练模型'}), 500
    else:
        return jsonify({'error': '不支持的文件类型'}), 400

if __name__ == '__main__':
    # 尝试加载模型
    load_trained_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
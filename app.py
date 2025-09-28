import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


app = Flask(__name__)

MODEL_PATH = "vgg16_malaria_detector_model.keras"
model = load_model(MODEL_PATH, compile=False)

@app.route('/')
def home():
    return render_template('index.html')  


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400


    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(50, 50))  
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    result = "UnParasitized (Malaria)" if prediction[0][0] > 0.5 else "Parasitized"

    return jsonify({
        "prediction": result,
        "confidence": float(prediction[0][0])
    })

if __name__ == "__main__":
    app.run(debug=True)

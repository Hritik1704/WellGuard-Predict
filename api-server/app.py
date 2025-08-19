from flask import Flask, request, jsonify
import sys
import  os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml-core'))
from inference import predict_heart, predict_diabetes

app = Flask(__name__)

@app.route('/predict/heart', methods=['POST'])
def heart():
    data = request.json['data']
    prediction = predict_heart(data)
    return jsonify({'confidence': prediction})

@app.route('/predict/diabetes', methods=['POST'])
def diabetes():
    data = request.json['data']
    prediction = predict_diabetes(data)
    return jsonify({'confidence': prediction})

if __name__ == '__main__':
    app.run(debug=True)

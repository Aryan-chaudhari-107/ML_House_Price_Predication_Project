
import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np

app = Flask(__name__)

# Load model and scaler
with open('regmodel.pkl', 'rb') as f:
    regmodel = pickle.load(f)

with open('scaling.pkl', 'rb') as f:
    scalar = pickle.load(f)


@app.route('/')
def home():
    return render_template('home.html')


# API Endpoint (Postman)
@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json['data']

    input_data = np.array(list(data.values())).reshape(1, -1)
    scaled_data = scalar.transform(input_data)

    prediction = regmodel.predict(scaled_data)

    return jsonify(float(prediction[0]))


# HTML Form Endpoint
@app.route('/predict', methods=['POST'])
def predict():

    data = [float(x) for x in request.form.values()]

    final_input = scalar.transform(
        np.array(data).reshape(1, -1)
    )

    prediction = regmodel.predict(final_input)

    output = round(prediction[0], 2)

    return render_template(
        'home.html',
        prediction_text=f'Predicted House Price: {output}'
    )


if __name__ == "__main__":
    app.run(debug=True)


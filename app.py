import numpy as np
import pickle
import os

from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained model (look in static/ folder)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "static", "model.pkl")
model = pickle.load(open(MODEL_PATH, "rb"))

# Encoding map matching the training notebook
TYPE_ENCODING = {
    "CASH_OUT": 1,
    "PAYMENT":  2,
    "CASH_IN":  3,
    "TRANSFER": 4,
    "DEBIT":    5,
}


@app.route('/')
def home():
    return render_template('index.html', prediction=None, error=None)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        transaction_type = request.form.get('type', '').strip()
        amount           = float(request.form.get('amount', 0))
        old_balance      = float(request.form.get('oldbalanceOrg', 0))
        new_balance      = float(request.form.get('newbalanceOrig', 0))

        # Validate
        if transaction_type not in TYPE_ENCODING:
            raise ValueError(f"Unknown transaction type: {transaction_type}")
        if amount < 0 or old_balance < 0 or new_balance < 0:
            raise ValueError("Amounts cannot be negative.")

        val = TYPE_ENCODING[transaction_type]
        input_array = np.array([[val, amount, old_balance, new_balance]])

        prediction = model.predict(input_array)[0]   # "Fraud" or "No Fraud"

        return render_template('index.html', prediction=prediction, error=None)

    except ValueError as e:
        return render_template('index.html', prediction=None, error=str(e))
    except Exception as e:
        return render_template('index.html', prediction=None,
                               error="An unexpected error occurred. Please try again.")


if __name__ == '__main__':
    app.run(debug=True)
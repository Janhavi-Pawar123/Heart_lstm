


'''
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.compare_models import evaluate_models
from flask import Flask, request, render_template
import pandas as pd
from src.predict import predict
import json



app = Flask(__name__)


@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    probability = None
    if request.method == 'POST':
        try:
            
            data = {
                "age": float(request.form['age']),
                "sex": int(request.form['sex']),
                "cp": int(request.form['cp']),
                "trestbps": float(request.form['trestbps']),
                "chol": float(request.form['chol']),
                "fbs": int(request.form['fbs']),
                "restecg": int(request.form['restecg']),
                "thalach": float(request.form['thalach']),
                "exang": int(request.form['exang']),
                "oldpeak": float(request.form['oldpeak']),
                "slope": int(request.form['slope']),
                "ca": int(request.form['ca']),
                "thal": int(request.form['thal'])
            }

            df = pd.DataFrame([data])
            probs = predict(df)
            probability = float(probs[0])
            result = "Yes, there is a risk" if probability >= 0.5 else "No, there is no risk"
        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('form.html', result=result, probability=probability)




@app.route('/compare')
def compare():
    with open("data/model_results.json", "r") as f:
        results = json.load(f)
    return render_template('compare.html', results=results)'''

'''@app.route('/compare')
def compare():
    from src.compare_models import evaluate_models
    results = evaluate_models()   # force fresh computation
    return render_template('compare.html', results=results)'''

'''@app.route('/compare')
def compare():
    try:
        with open("data/compare_results.json") as f:
            results = json.load(f)
    except FileNotFoundError:
        from src.compare_models import evaluate_models
        results = evaluate_models()
    return render_template('compare.html', results=results)


@app.route('/compare')
def compare():
    import json, os
    from src.compare_models import evaluate_models

    json_path = os.path.join("data", "compare_results.json")

    try:
        # Try to open existing JSON
        with open(json_path, "r") as f:
            content = f.read().strip()
            if not content:
                raise ValueError("Empty file")
            results = json.loads(content)

        # Ensure it’s valid dictionary
        if not isinstance(results, dict) or len(results) == 0:
            raise ValueError("Invalid JSON structure")

    except Exception as e:
        print(f"⚠️  compare_results.json invalid ({e}), regenerating...")
        results = evaluate_models()   # <--- rebuild and save new JSON

    return render_template("compare.html", results=results)



from src.compare_models import compute_feature_importance
import pandas as pd

@app.route('/explain')
def explain():
    try:
        df = pd.read_csv("data/feature_importance.csv")
    except FileNotFoundError:
        df = compute_feature_importance()
    return render_template('explain.html', features=df.to_dict(orient='records'))



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)'''



import os, sys, json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request, render_template
import pandas as pd
from src.predict import predict
from src.compare_models import evaluate_models, compute_feature_importance

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    result, probability = None, None
    if request.method == 'POST':
        try:
            data = {key: float(request.form[key]) for key in request.form}
            df = pd.DataFrame([data])
            probs = predict(df)
            probability = float(probs[0])
            result = "Yes, there is a risk" if probability >= 0.5 else "No, there is no risk"
        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('form.html', result=result, probability=probability)


# ------------------- MODEL COMPARISON -------------------
@app.route('/compare')
def compare():
    json_path = "data/compare_results.json"
    try:
        with open(json_path) as f:
            content = f.read().strip()
            if not content:
                raise ValueError("Empty file")
            results = json.loads(content)
            if not isinstance(results, dict) or len(results) == 0:
                raise ValueError("Invalid JSON structure")
    except Exception as e:
        print(f"⚠️  compare_results.json invalid ({e}), regenerating...")
        results = evaluate_models()

    return render_template('compare.html', results=results)


# ------------------- FEATURE IMPORTANCE -------------------
@app.route("/explain")
def explain():
    try:
        df = compute_feature_importance()

        # Convert to HTML safely
        html_table = df.to_html(classes='table table-striped table-bordered', index=False, justify='center')

        # Optional: convert to JSON for Plotly charts
        data_json = df.to_dict(orient='records')

        return render_template(
            "explain.html",
            table_html=html_table,
            data=data_json
        )
    except Exception as e:
        return f"<h3 style='color:red;'>⚠️ Error generating feature importance: {e}</h3>"



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)



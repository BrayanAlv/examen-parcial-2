from flask import Flask, request, render_template
import joblib
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# Cargar el Pipeline
PIPELINE_FILE = 'water_potability_pipeline.joblib'
try:
    pipeline = joblib.load(PIPELINE_FILE)
    print(f"fine")
except FileNotFoundError:
    print(f"error")
    pipeline = None
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    pipeline = None

# Nombres de las características
FEATURE_NAMES = [
    'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
    'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'
]

@app.route('/', methods=['GET'])
def home():
    """Renderiza la página principal con el formulario."""
    return render_template('index.html', prediction_text="", confidence_text="")

@app.route('/predict', methods=['POST'])
def predict():
    """Recibe los datos del formulario, predice y muestra el resultado."""
    if pipeline is None:
        return render_template('index.html',
                               prediction_text="Error: El modelo no está cargado.",
                               confidence_text="Revisa los logs del servidor.")

    try:
        # Obtener los datos del formulario
        features_list = [float(request.form.get(name, 0)) for name in FEATURE_NAMES]
        input_data = pd.DataFrame([features_list], columns=FEATURE_NAMES)

        # Predicción
        prediction_val = pipeline.predict(input_data)[0]
        probability_val = pipeline.predict_proba(input_data)[0]

        # Formatear resultado
        if prediction_val == 1:
            prediction_text = "Agua potable"
            confidence = probability_val[1]
            confidence_text = f"Confianza: {confidence * 100:.2f}%"
        else:
            prediction_text = "No potable"
            confidence = probability_val[0]
            confidence_text = f"Confianza: {confidence * 100:.2f}%"

    except Exception as e:
        prediction_text = f"Error en la predicción: {e}"
        confidence_text = ""

    return render_template('index.html',
                           prediction_text=prediction_text,
                           confidence_text=confidence_text)

if __name__ == "__main__":
    app.run(debug=True)

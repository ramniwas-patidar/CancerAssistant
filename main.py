from llmModel.model import Model
from CancerAssistant import CancerAssistant
from llmModel.dataHandler.data_handler import DataHandler

# import CancerAssistant

patient_data = {
    "radius_mean": 14.2,
    "texture_mean": 20.5,
    "perimeter_mean": 95.0,
    "area_mean": 600.0,
    "smoothness_mean": 0.1,
    "compactness_mean": 0.2,
    "concavity_mean": 0.3,
    "concave points_mean": 0.05,
    "symmetry_mean": 0.2,
    "fractal_dimension_mean": 0.06,

    "radius_se": 0.5,
    "texture_se": 1.2,
    "perimeter_se": 3.0,
    "area_se": 40.0,
    "smoothness_se": 0.005,
    "compactness_se": 0.02,
    "concavity_se": 0.03,
    "concave points_se": 0.004,
    "symmetry_se": 0.02,
    "fractal_dimension_se": 0.004,

    "radius_worst": 16.5,
    "texture_worst": 25.0,
    "perimeter_worst": 120.0,
    "area_worst": 900.0,
    "smoothness_worst": 0.15,
    "compactness_worst": 0.25,
    "concavity_worst": 0.35,
    "concave points_worst": 0.08,
    "symmetry_worst": 0.3,
    "fractal_dimension_worst": 0.08
}


# Initialize DataHandler and Model
dataHandler = DataHandler("https://raw.githubusercontent.com/gscdit/Breast-Cancer-Detection/refs/heads/master/data.csv")

# Pass dataHandler to Model
model = Model(dataHandler)

# Initialize CancerAssistant with model and dataHandler
assistant = CancerAssistant(model, dataHandler)

# Make prediction
assistant.predict_from_dict(patient_data)



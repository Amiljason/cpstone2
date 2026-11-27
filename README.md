# Diesel–Isobutanol PINN Diagnostic Suite

A Streamlit application that uses a Physics-Informed Neural Network (PINN) to estimate the isobutanol blend percentage in diesel fuel from engine telemetry. It also provides estimates of fuel economy, emissions, combustion stress, fuel-system wear, and maintenance recommendations.

## Features

- Predicts isobutanol blend percentage from engine telemetry.
- Uses dataset records or manual inputs.
- Estimates mileage and BSFC changes, soot reduction, and NOx shift.
- Reports combustion roughness, HPFP wear risk, and blended cetane number.
- Provides preventive maintenance recommendations.
- Includes an optional Gemini-powered engineering assistant.

## Telemetry inputs

The model uses four inputs:

| Input | Description |
| --- | --- |
| Engine RPM | Engine speed |
| Engine load | Load from 0.05 to 1.00 |
| Fuel flow | Fuel flow rate in g/s |
| Ignition delay | Estimated ignition delay in ms |

## Repository structure

```text
.
├── dashboard/
│   └── app.py
├── data/
│   └── diesel_isobutanol_augmented_dataset.csv
├── models/
│   ├── diesel_pinn_weights.pt
│   ├── diesel_scaler.pkl
│   └── ...
├── src/
│   ├── engine_analytics.py
│   ├── model.py
│   ├── physics_loss.py
│   ├── predict.py
│   ├── recommendations.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Setup

Clone the repository and enter its directory:

```bash
git clone https://github.com/Amiljason/cpstone2.git
cd cpstone2
```

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Install requirements:

```bash
pip install -r requirements.txt
```

## Run the dashboard

From the repository root:

```bash
streamlit run dashboard/app.py
```

The dashboard uses the trained model and scaler stored in `models/`.

## Train the model

To train the PINN using the dataset in `data/` and regenerate the model artifacts:

```bash
python src/train.py
```

Training saves the model weights and scaler under `models/`.

## Run sample predictions

To compare predictions against sample dataset records and run a manual example:

```bash
python src/predict.py
```

## Note

The dashboard's analytics are model-based estimates for exploration and should not be treated as certified measurements or a substitute for professional engine testing.

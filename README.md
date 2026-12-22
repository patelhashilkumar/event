<p align="center">
  <img src="docs/assets/banner.svg" alt="Blueprint Choke Point Analysis" width="100%">
</p>

<p align="center">
  <img alt="Python: Flask 2.3" src="https://img.shields.io/badge/Python-Flask%202.3-000000?logo=flask&logoColor=white">
  <img alt="vision: OpenCV" src="https://img.shields.io/badge/vision-OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="ML: TensorFlow 2.13" src="https://img.shields.io/badge/ML-TensorFlow%202.13-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="status: prototype" src="https://img.shields.io/badge/status-prototype-F59F00">
</p>

<p align="center"><b>A crowd-safety prototype for floor plans</b><br>
<i>Upload a floor plan, mark likely choke points and compare crowd levels.</i></p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> |
  <a href="#read-this-first"><b>Read this first</b></a> |
  <a href="#pipeline"><b>Pipeline</b></a>
</p>

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Read this first

This is a **prototype, not a safety tool**. The neural networks in `app.py` are built but **not trained**, and
several numbers in the report (such as evacuation impact and flow rate) are randomly generated. Do not use the
output for real safety decisions.

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Features

| Feature | What it does |
|---|---|
| **Upload** | Send a blueprint or floor plan image |
| **Marking** | Draws suspected choke points on the image |
| **Scenarios** | 25%, 50%, 75% and 100% (evacuation) occupancy |
| **Reports** | Saved, listed and deletable |
| **Settings** | Marker colour |

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Pipeline

<p align="center"><img src="docs/assets/flow.svg" alt="Animated diagram of how Blueprint Choke Point Analysis works" width="100%"></p>

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Quickstart

```bash
git clone https://github.com/patelhashilkumar/event.git
cd event
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000**.

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Repository

```text
app.py            Flask app, image analysis, simulation
requirements.txt  Python packages
settings.json     marker colour and settings
reports.json      saved reports
```

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## License

MIT

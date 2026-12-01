# GeoChange AI 🛰️

**Satellite Image Change Detection using Deep Learning**

GeoChange AI detects and visualizes changes between satellite images captured at different dates, using a Siamese U-Net. The web app is a dark monitoring dashboard: current vs compare panels (km²), a stacked land-cover chart, an interactive change map and a change legend.

## 🎯 Features

- Upload a *Before* and an *After* satellite image
- AI change mask (Siamese U-Net) with adjustable threshold
- Map views: Overlay, Change mask, After, Before
- Area statistics in km² (set the ground resolution in the sidebar)
- Indicative land-cover classes (colour-index based, not a trained classifier)

## 📁 Project Structure

```text
GeoChange-AI/
├── app/
│   ├── streamlit_app.py        # entry point
│   ├── services.py             # model loading + cached inference
│   ├── components/             # sidebar, topbar, panels, charts
│   ├── views/                  # dashboard, about
│   └── styles/theme.css
├── src/                        # model, training, evaluation, analysis
├── notebooks/
├── results/best_model.pth      # trained weights (required by the app)
├── requirements.txt
└── README.md
```

## 🚀 Run

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## 📦 Dataset

The LEVIR-CD dataset is **not included** (too large). To retrain, download it and place it in `dataset/` with `train/ val/ test/` folders, each containing `A/`, `B/` and `label/`. The app itself does not need the dataset, only `results/best_model.pth`.

## 👩‍💻 Author

**Safa Hamdi** — [safa-hmd](https://github.com/safa-hmd)

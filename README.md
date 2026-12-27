# 🌿 LeafLens

**Vision-Based Classification of Diverse Ornamental Plant Species**
REVA University · RIO programme

Upload a plant photo and LeafLens tells you its name, how sure it is, and how to
care for it. If it isn't sure, it says so instead of guessing.

**Try it online:** https://priyeshdarvin803-svg.github.io/LeafLens/
(nothing to install; your photos stay on your device)

## Start the app on your computer

1. Install **Python 3.11** from [python.org](https://www.python.org/downloads/release/python-3119/).
   On Windows, tick *"Add python.exe to PATH"*.
2. Download this project (on GitHub: green **Code** button → **Download ZIP**) and unzip it.
3. Double-click the start file:
   - **Mac:** `Start LeafLens.command`. If it is blocked, open System Settings →
     Privacy & Security and choose *Open Anyway*.
   - **Windows:** `Start LeafLens.bat`

The first start installs everything (about 2 GB, one time) and takes a while.
Your browser opens by itself when the app is ready. The models are already
trained, so there is nothing else to set up.

## What it does

- **Names the plant** and shows the top 3 guesses
- **Why this plant?** A heatmap of the parts of the photo that mattered most
- **Is it safe at home?** For pets and children
- **Grow it right:** water, sunlight, soil mix in %, fertilizer and pests
- **Oxygen level:** lower, medium or higher (an estimate for most plants)

**The 13 plants it knows:** Aloe Vera, Bamboo, Damask Rose, Echeveria, Geranium,
Gold Croton, Hibiscus, Indian Borage, Insulin Plant, Mirabilis Jalapa, Rain Lily,
Song of India and Zinnia. A photo of any other plant can still get a wrong name.

## Results

Tested on 325 photos the models never trained on:

| Model | Accuracy |
|---|---|
| Keras EfficientNetB0 | 98.8% |
| YOLOv8n-cls | 99.1% |
| **Both, averaged (used by the app)** | **99.4%** |

The test photos come from the same collections as the training photos, so expect
lower accuracy on photos from other places.

## What's in the folders

| Folder | Contents |
|---|---|
| `src/` | The Python code |
| `static/` | The web page |
| `models/` | The two trained models |
| `data/` | Plant care information (`plant_info.json`) |
| `reports/` | Test results and charts |
| `configs/` | Settings |

The dataset photos are not included because of their size. You only need them to
train the models again.

**Built with** Python, TensorFlow/Keras, YOLOv8, OpenCV and FastAPI.

## Team

Priyesh Darvin Elias, Yuvaraju Karthik, Navadheep GP, Prakyath Acharya
Faculty guide: Prof. Swarnali Nath

# MotionAugment AI

> **GenAI-Powered Athlete Motion Data Augmentation & Robustness Platform**

MotionAugment AI is an academic research platform that uses a **Conditional Variational Autoencoder (CVAE)** to generate synthetic athlete motion sequences from sports videos, then evaluates whether this synthetic data improves downstream machine learning performance.

---

## Project Overview

Athlete motion datasets are often small and limited in diversity. Models trained on limited data may fail to generalize to athletes with different movement speeds, body proportions, or recording conditions.

MotionAugment AI addresses this by:

1. Accepting sports movement videos
2. Extracting human pose landmarks using MediaPipe Pose
3. Converting landmarks into structured temporal motion sequences
4. Learning motion distributions using a Conditional Variational Autoencoder (CVAE)
5. Generating new synthetic motion sequences conditioned on activity class
6. Comparing CVAE augmentation against traditional coordinate-space augmentation
7. Evaluating generated data using Random Forest and SVM classifiers
8. Tracking and comparing experiments

---

## Architecture

```
Sports Video
     │
     ▼
MediaPipe Pose Extraction
     │  33 landmarks (x, y, z_relative, visibility) per frame
     ▼
Motion Sequence Preparation
     │  Fixed-length windows, normalization, train/val/test split
     ▼
┌────────────────────────────────────────────────────────┐
│          Conditional Variational Autoencoder           │
│                                                        │
│  Input Sequence ──► Encoder ──► μ, log σ²             │
│                          │                            │
│                   Reparameterization                   │
│                   z = μ + σ·ε,  ε ~ N(0,I)            │
│                          │                            │
│          Activity Label ──► Decoder ──► Generated Seq  │
│                                                        │
│  Loss = Reconstruction Loss + β · KL Divergence        │
└────────────────────────────────────────────────────────┘
     │
     ▼
Downstream Evaluation
     │  Random Forest / SVM
     │  4 conditions: original / +traditional / +CVAE / +both
     ▼
Experiment Tracking & Comparison
```

### CVAE Mathematics

The CVAE maximizes the Evidence Lower Bound (ELBO):

$$\mathcal{L} = \mathbb{E}_{q_\phi(z|x,c)}[\log p_\theta(x|z,c)] - \beta \cdot D_{KL}(q_\phi(z|x,c) \| p(z))$$

**Reconstruction loss:** MSE between original and reconstructed motion sequence.

**KL divergence (closed-form):**
$$D_{KL} = -\frac{1}{2} \sum_d \left(1 + \log\sigma_d^2 - \mu_d^2 - \sigma_d^2\right)$$

**Reparameterization trick:** Allows backpropagation through the sampling step:
$$z = \mu + \sigma \cdot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$

The β parameter (beta-VAE) controls the trade-off between reconstruction fidelity and latent space disentanglement.

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Frontend | React, Vite, TypeScript, Tailwind CSS, Framer Motion, Recharts |
| Backend | Python 3.11+, FastAPI, Uvicorn |
| Database | MySQL 8.0+, SQLAlchemy 2.x, PyMySQL |
| Generative AI | PyTorch — Conditional VAE |
| Computer Vision | MediaPipe Pose, OpenCV |
| Machine Learning | scikit-learn (Random Forest, SVM) |
| Data | NumPy, Pandas, Matplotlib |

---

## Prerequisites

- Python 3.11+ (tested on 3.14)
- Node.js 18+ and npm
- MySQL 8.0+ running locally
- Git

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd GENAI
```

### 2. MySQL Setup

Install MySQL Server if not already installed. Then:

```sql
CREATE DATABASE motionaugment_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'motionuser'@'localhost' IDENTIFIED BY 'yourpassword';
GRANT ALL PRIVILEGES ON motionaugment_db.* TO 'motionuser'@'localhost';
FLUSH PRIVILEGES;
```

### 3. Backend Setup

```bash
cd backend

# Copy and configure environment
cp .env.example .env
# Edit .env with your MySQL credentials

# Install Python dependencies
pip install -r requirements.txt

# Run the server
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.
API documentation: `http://localhost:8000/docs`

### 4. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at `http://localhost:5173`.

---

## Configuration

All backend configuration is done via `.env` file (copy from `.env.example`):

```env
DB_HOST=localhost
DB_PORT=3306
DB_NAME=motionaugment_db
DB_USER=your_mysql_username
DB_PASSWORD=your_mysql_password

GEMINI_API_KEY=   # Optional — for the AI assistant
```

---

## Usage Guide

### Step 1: Create a Dataset

1. Open the app at `http://localhost:5173`
2. Navigate to **Datasets**
3. Click **New Dataset** — provide name, sport category, and activity labels (e.g., "walking, running, jumping")

### Step 2: Upload Videos

1. Navigate to **Datasets** → select your dataset
2. Upload sports videos (MP4, MOV, AVI)
3. Assign each video an **activity label**, **athlete ID**, and **session ID**

> **Important:** Assign unique athlete or session IDs. The system will use these to split data by athlete/session, preventing data leakage.

### Step 3: Extract Pose Landmarks

1. Navigate to **Pose Studio**
2. Select your dataset and click **Extract Pose** for each video
3. MediaPipe extracts 33 body landmarks per frame
4. Review detection rate and download CSV/JSON/NPZ

> **Note:** MediaPipe's z-coordinate is a relative depth estimate based on hip width heuristics, not accurate metric-scale 3D reconstruction.

### Step 4: Prepare Motion Sequences

1. Navigate to **Motion Preparation**
2. Configure: sequence length (e.g., 30 frames), stride, features (x, y, z)
3. Enable normalization (hip-centered, torso-scaled)
4. Click **Prepare Sequences**

> **Critical:** Train/validation/test splits are performed by athlete/session ID *before* any augmentation to prevent data leakage.

### Step 5: Train the CVAE

1. Navigate to **CVAE Studio**
2. Configure hyperparameters:
   - **Latent Dimension:** 32–128 (higher = more expressive)
   - **Beta:** 1.0 = standard VAE; >1.0 = more disentangled
   - **Epochs:** 50–200
   - **Learning Rate:** 0.001
3. Click **Start Training**
4. Monitor loss curves in real-time

> **Note:** The CVAE requires labelled data for conditional generation. If labels are unavailable, it falls back to unconditional VAE mode.

### Step 6: Generate Synthetic Motion

1. In **CVAE Studio** → **Generate** tab
2. Select a trained checkpoint, choose activity label, set count
3. Generated sequences are validated for NaN/Inf, value range, and diversity
4. Download as NPZ or CSV

### Step 7: Run ML Evaluation

1. Navigate to **Evaluation Studio**
2. Create experiments for all four conditions:
   - **Original only**
   - **Original + Traditional augmentation**
   - **Original + CVAE generated**
   - **Original + Both**
3. All conditions use the **same held-out test set**
4. Compare accuracy, F1, precision, recall, confusion matrices

### Step 8: Compare Experiments

1. Navigate to **Experiments**
2. Select multiple experiments to compare
3. View side-by-side bar charts of all metrics

---

## Running Tests

```bash
cd backend
python -m pytest -v
```

Tests cover:
- CVAE encoder/decoder shapes
- Reparameterization trick (stochastic in training, deterministic in eval)
- Loss function correctness (KL = 0 for prior, total = recon + β·KL)
- Loss decreases during training
- Generation produces valid, diverse sequences
- All augmentation methods preserve shape
- Classifiers produce correct metric structure
- No test-set leakage in evaluation

---

## Project Structure

```
GENAI/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app
│   │   ├── core/
│   │   │   ├── config.py              # Settings from .env
│   │   │   └── database.py            # SQLAlchemy engine + session
│   │   ├── api/routes/                # FastAPI routers
│   │   ├── models/                    # SQLAlchemy ORM models
│   │   ├── schemas/                   # Pydantic v2 schemas
│   │   ├── services/
│   │   │   └── pose_service.py        # MediaPipe extraction
│   │   ├── ml/
│   │   │   ├── cvae/                  # CVAE architecture
│   │   │   │   ├── encoder.py         # Encoder: input → μ, log σ²
│   │   │   │   ├── decoder.py         # Decoder: z, label → sequence
│   │   │   │   ├── model.py           # CVAE (encoder + reparam + decoder)
│   │   │   │   ├── loss.py            # Recon loss + β·KL divergence
│   │   │   │   ├── train.py           # Training loop
│   │   │   │   └── generate.py        # Sampling from prior
│   │   │   ├── classifiers/
│   │   │   │   ├── random_forest.py   # RF evaluation
│   │   │   │   └── svm.py             # SVM evaluation
│   │   │   └── preprocessing/
│   │   │       └── augmentation.py    # Traditional augmentation
│   │   └── utils/
│   │       └── job_tracker.py         # In-memory background job status
│   ├── storage/                       # File storage (not in Git)
│   ├── tests/                         # pytest tests
│   ├── requirements.txt
│   ├── .env.example
│   └── pytest.ini
├── frontend/
│   ├── src/
│   │   ├── pages/                     # React page components
│   │   ├── components/                # Reusable components
│   │   ├── services/api.ts            # Axios API client
│   │   ├── types/index.ts             # TypeScript interfaces
│   │   └── hooks/useApi.ts            # API hooks
│   └── package.json
└── README.md
```

---

## Limitations

1. **MediaPipe z-coordinate:** Relative depth, not true 3D reconstruction. 2D coordinate augmentations (rotation, etc.) do not simulate genuine 3D camera-angle changes.
2. **CVAE generation quality:** Generated sequences may not be anatomically perfect. Diversity and realism depend on dataset size and quality.
3. **Small datasets:** With fewer than ~100 sequences per class, CVAE may not learn a meaningful latent distribution. Collect diverse data.
4. **Background jobs:** Long-running tasks (training, extraction) use in-memory status tracking. Progress is lost if the server restarts.
5. **No GPU required:** CVAE training runs on CPU but will be slow for large datasets. CUDA is used automatically if available.
6. **Conditional generation:** Requires labelled activity classes. Without labels, only unconditional generation is available.

---

## Academic Context

This project demonstrates:

- **Generative AI for data augmentation:** The CVAE learns the latent distribution of motion patterns, enabling principled generation of diverse synthetic sequences that preserve motion structure.
- **Scientific rigor:** Train/test splits are performed before augmentation to prevent leakage. All four experimental conditions use identical test sets.
- **Comparative evaluation:** The four-condition comparison (original, +traditional, +CVAE, +both) provides a controlled evaluation of augmentation effectiveness.
- **Reproducibility:** Random seeds are configurable and stored with every experiment.

---

## License

MIT License — Academic use


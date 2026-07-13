# MiniCorteX

MiniCorteX is a small Python-based image inspection service built for the AgilXAI coding challenge.

The system takes an image of a product part, checks it for possible visual anomalies using simple image-level rules, and returns a structured inspection result. The result is then passed to an LLM, which explains it in simple wording for a factory floor manager.

The project also includes a FastAPI endpoint so the full inspection pipeline can be tested through a REST API.

## How the Pipeline Works

The pipeline has two main parts.

1. The image inspector checks brightness, contrast, and edge density.
2. The inspection result is passed to an LLM, which turns the technical result into a short explanation for a non-technical factory manager.

The LLM does not decide if a defect exists. The defect decision comes from the inspection logic. The LLM is only used to explain the result.

## Project Structure

```text
MiniCorteX/
│
├── README.md
├── requirements.txt
├── .env.example
├── LEAD_NOTES.md
├── .gitignore
│
├── sample_images/
│
├── src/
│   ├── __init__.py
│   ├── inspector.py
│   ├── llm_insight.py
│   └── main.py
│
└── tests/
    ├── __init__.py
    └── test_inspector.py
```

## Task 1 Approach

For Task 1, I chose the rule-based image inspection option.

The inspector uses three simple image properties:

- Average brightness
- Image contrast
- Edge density

Brightness is calculated using the average grayscale pixel value.

Contrast is calculated using the standard deviation of the grayscale pixel values.

Edge density is calculated by checking how often there is a strong intensity difference between neighbouring pixels.

I chose this approach because the challenge had a strict time limit. A rule-based system was faster to build, easy to test, and easy to explain during a code walkthrough.

This is a prototype anomaly detector and is not intended to replace a trained production defect detection model.

## LLM API

The project uses the OpenAI API for the conversational insight layer.

The structured inspection result is sent to the LLM with a clear prompt. The model then returns a short explanation written for a factory floor manager.

The LLM is instructed not to invent root causes or machine problems that are not available in the inspection result.

If the API is unavailable, times out, or reaches a rate or quota limit, the system returns a local fallback message instead.

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/AliSher11656/MiniCorteX.git
cd MiniCorteX
```

### 2. Create a virtual environment

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Create the environment file

Create a file called:

```text
.env
```

in the root project folder.

Use `.env.example` as a template:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=your_openai_model_name
```

Add your own OpenAI API key and model name.

The `.env` file is excluded from Git and should not be committed.

## Run the API

Start the FastAPI service with:

```bash
uvicorn src.main:app --reload
```

The service will run locally at:

```text
http://127.0.0.1:8000
```

The FastAPI Swagger page is available at:

```text
http://127.0.0.1:8000/docs
```

## Test the Inspection Endpoint

Open the Swagger page and select:

```text
POST /inspect
```

Click `Try it out`, upload an image, and click `Execute`.

The API returns the inspection result and manager-facing insight in one response.

Example:

```json
{
  "inspection": {
    "image_filename": "test_part.png",
    "status": "no_defect_detected",
    "confidence_score": 0.9,
    "defect_type": "none",
    "recommendation": "No immediate QA action required.",
    "processing_time_ms": 9.28
  },
  "insight": "No defect was detected in the inspected image with 90% confidence. No immediate QA action required."
}
```

## Run the Unit Tests

Run:

```bash
pytest -v
```

The tests cover:

- Expected inspection response structure
- High edge density anomaly detection
- Missing image files
- Unsupported file formats
- Corrupted image files

## Design Decisions

I kept the image inspection logic separate from the LLM integration.

`inspector.py` is responsible for image analysis and the defect decision.

`llm_insight.py` is responsible for explaining the structured inspection result.

`main.py` connects both parts and exposes them through FastAPI.

I used this structure because each part has one clear responsibility and can be tested or changed separately.

I also added a fallback response for the LLM layer. The image inspection still works even if the external API is unavailable.

## Limitations

The current detector uses fixed thresholds.

This means results can change because of lighting, camera exposure, product type, or image quality.

The current edge-density rule can identify strong visual changes, but it cannot confirm the exact physical defect type.

The system should therefore be treated as a small prototype and not as a production quality inspection model.

## What I Would Improve With More Time

The first thing I would improve is the defect detection logic.

I would collect real normal and defective product images and test the system on different lighting and camera conditions.

After that, I would replace the fixed rules with a trained anomaly detection model or another computer vision model that is calibrated using real factory data.

I would also add API tests and store inspection history so results can be tracked over time.

## AI Tool Usage

I used ChatGPT and Claude Code as a coding assistant during the challenge.

It helped me with the project structure, code generation, debugging, and documentation. I reviewed and tested the implementation and made sure I understood the logic and decisions used in the project.

## Time Log

- Project setup and structure: 10 minutes
- Task 1 image inspection logic and tests: 40 minutes
- Task 2 LLM insight layer: 20 minutes
- FastAPI bonus: 20 minutes
- LEAD_NOTES.md: 20 minutes
- README and final review: 15 minutes

**Total time: approximately 2 hours**

The time log should be updated with the actual final time before submission if there is any difference.

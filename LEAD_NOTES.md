# Tech Lead Notes

## Section A - Team Task Breakdown

If I was leading this task with two junior interns, I would first explain the full pipeline so everyone understands how the parts connect.

I would take responsibility for the project structure, inspection decision logic, and final integration. I would also review the code before merging the different parts.

The first intern would work on Task 1 image processing. This would include image validation, brightness, contrast, edge calculations, and unit tests. The second intern would work on Task 2, including the LLM API, prompt, response handling, and fallback logic.

I would split the work this way so both interns can work in parallel. I would keep the integration with me because changes between Task 1 and Task 2 can affect the full pipeline.

The daily standup would be around 10 to 15 minutes. Each person would share what they completed, what they are doing next, and any blockers. Technical problems that need more discussion would be handled separately after the standup.

## Section B - Risk Log

**1. Changes in lighting or camera conditions**

Lighting and camera settings could change the image values even when there is no real defect.

**Mitigation:** Standardize the camera and lighting setup and add image normalization before inspection.

**2. False defect detections**

The current fixed thresholds may not work for every product or production line.

**Mitigation:** Collect labelled factory images, tune the detection logic using real data, and later move to a trained anomaly detection model.

**3. Unsupported information from the LLM**

The LLM may mention a root cause that is not available in the inspection data.

**Mitigation:** Keep the prompt strict and only allow the LLM to explain the inspection result. The LLM should not make the defect decision.

## Section C - What I Would Improve

If I had two extra days, I would first improve the defect detection logic.

The rule-based approach is simple and suitable for this challenge, but fixed thresholds are not enough for a real factory environment. I would collect normal and defective product images and build a more reliable anomaly detection approach. I would also test it under different lighting conditions and product variations.

I would focus on this first because improving detection accuracy is more important than adding extra features around an unreliable detector.

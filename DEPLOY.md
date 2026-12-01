# Deploy LabelAudit

1. Extract the ZIP and commit its contents at the root of a GitHub repository. Include the hidden .github directory and .gitignore, plus render.yaml, assets/ and web/. Push the extracted files instead of the archive.
2. In the [Render dashboard](https://dashboard.render.com/), choose **New > Blueprint** and connect the repository. The included render.yaml creates one Free Python web service.
3. Open the service URL. Render checks /healthz. The Free service can sleep when idle, so open the URL before a presentation.

The public service uses the bundled dataset. Visitors can review labels, preview corrections, run both benchmarks and export results. Local mode also supports CSV imports and Ollama drafting. Browser decisions are stored per URL origin.

For manual setup, choose a Free Python web service. Set the build command to `python -m pip install -r requirements.txt`, the start command to `python app.py --host 0.0.0.0 --demo-only`, and the health check to `/healthz`. Set PYTHON_VERSION to 3.12.12 and OPENBLAS_NUM_THREADS to 1. The app reads Render's PORT variable.

[Render Blueprint reference](https://render.com/docs/blueprint-spec) | [Free service limits](https://render.com/docs/free)

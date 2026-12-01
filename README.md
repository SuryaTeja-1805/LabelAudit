# LabelAudit
## Image dataset quality review and label correction

A Python, Data Science, Machine Learning, and Deep Learning project with optional local Generative AI drafting, aligned with the BrainOvision internship domain.

LabelAudit flags suspicious labels, surfaces conflicting duplicate images, lets a reviewer keep, relabel, or exclude records, and measures how those decisions affect a classifier on an independent holdout.

## Run the project

Requires Python 3.12 or newer. Run from the extracted LabelAudit folder:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8790/. The bundled benchmark and trained weights allow offline operation after installing NumPy. The server binds to the local loopback address.

## Live demo

1. Open a top-ranked sample in the review queue. The selected image and its exact or near duplicate may show different dataset labels.
2. Check the independent fold prediction and the other CNN neighbors. Choose **Keep label**, **Relabel**, or **Exclude**. Use **Undo** to revert the last action.
3. Filter by signal, review state, observed class, or sample ID. Review decisions are stored in the current browser and reopening the same CSV bytes restores the corresponding review.
4. Click **Evaluate decisions** to fit the same classification head before and after the changes. Both models use the untouched official test set. Open the confusion matrix to see which digits are confused.
5. Download the reviewed dataset and a separate review log. The source data remains accessible through the sample CSV.
6. Import a compatible CSV using the included sample format. Use 50–2,500 rows, labels 0–9 and 64 pixel intensities 0–16. Imports require two observed classes and five independent visual groups. Imported datasets get review and export features. Their independent accuracy is unavailable because no test split is uploaded.

## Technical design

### Review Budget Lab and correction preview

Run the budget experiment to compare combined ranking, model disagreement, and random review at 10, 25, and 50 inspected rows. Each method sees the same 175 injected errors per run. Five fixed random seeds are used for each of three scenarios. Borderline handwriting targets the 350 originals whose nearest competing raw-pixel centroid is closest relative to their own centroid. It replaces labels with that competing digit. The tables show mean errors found and the observed min–max range. These are controlled experiments on the bundled dataset.

Select **Preview relabel** before saving to compare the current review and proposed label on the same group-held-out probes. The selected sample's fold is excluded from these probes. The evaluation references are the original noisy labels, so the output measures agreement for diagnosis. The official test set remains reserved for **Evaluate decisions**. Preview sends no edit to browser storage or the export.

| Component | Implementation |
|---|---|
| Reference representation | A NumPy CNN with a trainable 3 × 3 convolution, average pooling and nonlinear dense layer learns 48-dimensional image embeddings from a separate reference subset. |
| Sample quality signal | Fit five ridge classification heads. Each reviewed sample receives a score from a head that did not train on it. Exact copies and detected near-copy links are grouped into folds. |
| Duplicate evidence | Exact images are grouped by pixel bytes. Near-copy candidates use a threshold on normalized pixel RMS distance. CNN cosine similarity retrieves up to three other neighbors for reviewer context. |
| Review score | Combines the held-out classifier margin, neighbor label agreement and duplicate conflict flags. The display score controls review ordering. |
| Benchmark | Compare the original and reviewed labels using identical embeddings, ridge regularization and 1,797 official test records. Report accuracy, balanced accuracy and the reviewed confusion matrix. |
| Efficiency | The CNN embeddings are computed once per dataset. Neighbor retrieval runs in blocks of 160 rows and uses partial top-k selection, avoiding a full retained pairwise matrix. The search remains quadratic in time. Reopening an identical CSV reuses its cached audit while resident. |
| Review handoff | Export corrected rows and a separate change log with sample ID, original label and decision. Progress is stored in browser local storage, with an undo stack for the current session. |

## Data and evaluation

Source: E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository (1998), [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The prepared data bundle removes exact duplicate training pixels and excludes any exact copy of an official test example from both fit subsets. It includes 1,800 originals selected from the published training partition and the official test partition. The CNN trains separately on 1,450 other training images. The demo flips 175 original labels and adds 30 exact and 30 lightly perturbed copies with intentionally conflicting labels. Those known injected errors measure queue ranking. The app does not disclose per-row answers.

The queue reports precision at 50 and average precision against the injected errors. It compares the combined score with a five-fold ridge baseline using raw pixels. These results describe deliberately introduced noise on one digit dataset. Generalizing to naturally mislabeled data requires an independent audit with verified labels. A small edit batch may improve, worsen, or leave the official holdout score unchanged.

Regenerate the dataset and train the CNN (network required for the public dataset):

```
python prepare.py
```

Run the bundled verification:

```
python verify.py
```

## Optional AI summary

Start a local Ollama service, download an instruction model, and set its name before launching LabelAudit. Example for PowerShell:

```powershell
ollama pull llama3.2:1b
$env:LABELAUDIT_OLLAMA_MODEL = "llama3.2:1b"
python app.py
```

Select **Draft AI summary** to send aggregate counts and measured benchmark results to the local model. Images and individual labels are omitted. The core review and export workflow requires no language model.

On Windows, after installing dependencies, double-click Start-LabelAudit.cmd to use port 8794. Keep its window open during the demo.

## Deployment

See [DEPLOY.md](DEPLOY.md) for GitHub and Render setup.

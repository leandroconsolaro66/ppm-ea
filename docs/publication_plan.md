# Publication Plan

Step-by-step plan for publishing PPM-EA publicly and making the paper citable.

---

## Overview: Recommended Order

```
Step 1: GitHub — push code + README
Step 2: GitHub Release — create v1.0.0 tag + attach paper PDF
Step 3: Zenodo — connect GitHub, generate DOI for repository
Step 4: Update CITATION.cff with real DOI and GitHub URL
Step 5: arXiv — submit preprint (optional but recommended)
Step 6: Post on X, LinkedIn, etc.
```

Total time: 1–2 hours for steps 1–4. arXiv takes 1–7 days for moderation.

---

## Step 1 — Push to GitHub

### 1.1 Create the repository on GitHub

1. Go to https://github.com/new
2. Fill in:
   - **Repository name:** `ppm-ea`
   - **Description:** `Controlled simulation framework for studying evaluation-induced collapse in LLM agent performance measurement`
   - **Visibility:** Public
   - **Do NOT initialize with README** (you already have one)
   - **Do NOT add .gitignore or license** (already have those too)
3. Click **Create repository**

### 1.2 Push from your local machine

```bash
cd "C:\Users\Le\Desktop\jarvis_v2\ppm_ea"

git init
git branch -M main

# Stage everything (verify what's included with `git status` first)
git add .
git status

# Commit
git commit -m "Initial release: PPM-EA simulation framework + real-agent pilot"

# Connect to GitHub (replace with your actual username)
git remote add origin https://github.com/leandroconsolaro66/ppm-ea.git

# Push
git push -u origin main
```

### 1.3 Verify

Open https://github.com/leandroconsolaro66/ppm-ea in your browser.
Confirm the README renders correctly and all figures load.

---

## Step 2 — Create v1.0.0 Release

### 2.1 Create the release

1. Go to your repo → **Releases** (right sidebar) → **Create a new release**
2. Fill in:
   - **Tag:** `v1.0.0` (create new tag)
   - **Target:** `main`
   - **Release title:** `PPM-EA v1.0.0 — Initial Public Release`
   - **Description:** paste the content from `outreach/github_release_text_v1.md`
3. **Attach files:**
   - Upload `paper/paper_camera_ready.pdf` (drag and drop into the "Attach binaries" area)
4. Click **Publish release**

### 2.2 Why v1.0.0

Using semantic versioning from the start signals stability. Zenodo will capture this exact release as the citable snapshot.

---

## Step 3 — Connect Zenodo (Get DOI)

Zenodo gives the repository a permanent, citable DOI (e.g., `10.5281/zenodo.1234567`).

### 3.1 Setup (one-time)

1. Go to https://zenodo.org and sign in with your GitHub account
2. Go to https://zenodo.org/account/settings/github/
3. Find your `ppm-ea` repository in the list and **toggle it ON**
4. Zenodo will now watch for new GitHub releases

### 3.2 Trigger (automatic)

Once you publish the v1.0.0 release on GitHub (Step 2), Zenodo automatically:
- Archives the release
- Assigns a DOI (takes 1–5 minutes)
- Sends you an email with the DOI

The DOI will look like: `https://doi.org/10.5281/zenodo.XXXXXXX`

### 3.3 Update CITATION.cff

After receiving the DOI, update `CITATION.cff`:

```yaml
doi: '10.5281/zenodo.XXXXXXX'          # ← add this line
repository-code: 'https://github.com/leandroconsolaro66/ppm-ea'
```

Commit and push the update:

```bash
git add CITATION.cff
git commit -m "Add Zenodo DOI to CITATION.cff"
git push
```

Also update the BibTeX block in `README.md` to include `doi = {10.5281/zenodo.XXXXXXX}`.

---

## Step 4 — Update All Placeholder URLs

After publishing, do a global find-and-replace in the repo:

```
leandroconsolaro66 → your actual username
```

Files to update:
- `README.md` (2 occurrences)
- `CITATION.cff` (1 occurrence)
- `docs/reproduction.md` (1 occurrence)

Commit and push:

```bash
git add README.md CITATION.cff docs/reproduction.md
git commit -m "Update GitHub URLs with real username"
git push
```

---

## Step 5 — Submit to arXiv (Optional but Recommended)

arXiv gives the paper a permanent `arXiv:XXXX.XXXXX` identifier, recognized by the research community.

### 5.1 Requirements

- An arXiv account (https://arxiv.org/user/register)
- The paper as a PDF (you have `paper/paper_camera_ready.pdf`)
- A LaTeX source OR just the PDF (PDF-only submissions are accepted)
- An institutional email is helpful but not strictly required

### 5.2 Submission steps

1. Go to https://arxiv.org/submit
2. Select category: **cs.LG** (Machine Learning) or **cs.AI**
   - Add cross-list: **cs.SE** (Software Engineering) — relevant for agent evaluation
3. Fill in:
   - **Title:** `Persistent Performance Models for Failure Regime Analysis in Simulated LLM Agents: A Controlled Ablation Study`
   - **Authors:** Your name
   - **Abstract:** copy from `paper/paper_camera_ready.md` — the Abstract section
4. Upload `paper_camera_ready.pdf`
5. Submit — moderation takes 1–7 business days

### 5.3 After acceptance

- Update README.md with `[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)`
- Update CITATION.cff with `arxiv:` field
- Update BibTeX in README

---

## Step 6 — Optional: OSF or Zenodo as Paper Mirror

If arXiv is not available/appropriate, use Zenodo directly for the paper:

1. Go to https://zenodo.org/uploads/new
2. Upload `paper_camera_ready.pdf`
3. Fill in title, authors, description (use `outreach/project_blurb_long.md`)
4. Set license: CC BY 4.0 (or CC BY-NC 4.0 if you prefer)
5. Publish → get DOI for paper specifically

This gives the paper its own DOI separate from the code repository.

---

## Recommended Timeline

| Day | Action |
|:--|:--|
| Day 1 | Push to GitHub, create v1.0.0 release |
| Day 1 | Connect Zenodo, get repository DOI |
| Day 2 | Update CITATION.cff and README with real URLs/DOI |
| Day 2 | Post on X (use `outreach/x_post_en.md`) |
| Day 3–5 | Submit to arXiv |
| Day 7–14 | arXiv paper appears; update README with arXiv badge |

---

## What You'll Have at the End

| Artifact | Where | Citable as |
|:--|:--|:--|
| Code + paper | GitHub | `github.com/YOUR-USERNAME/ppm-ea` |
| Repository snapshot | Zenodo | `doi.org/10.5281/zenodo.XXXXXXX` |
| Preprint paper | arXiv | `arxiv.org/abs/XXXX.XXXXX` |

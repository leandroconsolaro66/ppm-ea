# GitHub Release Checklist — v1.0.0

Complete these tasks before and after making the repository public.
Check each item as you go.

---

## Pre-Release: Repository Content

### Code & Structure
- [ ] All entry-point scripts run from root without errors:
  - `python demo.py`
  - `python run_experiment.py`
  - `python post_run_report.py`
  - `python run_verifier_study.py`
  - `python verifier_comparison_report.py`
  - `python figures/generate_figures.py`
- [ ] `real_agent_pilot/run_real_pilot.py --dry-run` completes without errors
- [ ] No secrets, API keys, or personal data in any tracked file
- [ ] No large binary files that shouldn't be in git (>10 MB)
- [ ] `__pycache__/` and `.pyc` files are gitignored

### Documentation
- [ ] `README.md` renders correctly (check on GitHub preview or VS Code)
- [ ] All relative links in README work (`docs/`, `paper/`, `figures/`)
- [ ] `leandroconsolaro66` placeholder replaced with real username in:
  - [ ] `README.md` (2 occurrences)
  - [ ] `CITATION.cff`
  - [ ] `docs/reproduction.md`
- [ ] `docs/reproduction.md` — commands are accurate and tested
- [ ] `docs/methodology.md` — formulas match the actual code
- [ ] `docs/limitations.md` — complete and honest

### Paper
- [ ] `paper/paper_camera_ready.pdf` opens and renders correctly
- [ ] All figure images in PDF are visible (not broken)
- [ ] Paper abstract matches the README abstract section
- [ ] References are correct (no [UNVERIFIED] citations left in)

### Metadata
- [ ] `LICENSE` file is present and correct (MIT, year=2026)
- [ ] `CITATION.cff` has correct title, date, and license
- [ ] `requirements.txt` is up to date
- [ ] `.gitignore` excludes `__pycache__/`, `*.pyc`, `paper/cr_body.html`

### Results Files
- [ ] `logs/results.json` — present and valid JSON
- [ ] `logs/verifier_study_results.json` — present and valid JSON
- [ ] `real_agent_pilot/logs/pilot_results.json` — present and valid JSON
- [ ] All 5 simulation figures present: `figures/fig1_*.png` → `fig5_*.png`
- [ ] Both pilot figures present: `real_agent_pilot/figures/figR1_*.png`, `figR2_*.png`

---

## GitHub Setup

- [ ] Repository created on GitHub:
  - Name: `ppm-ea`
  - Visibility: Public
  - No auto-generated README, .gitignore, or license (you have yours)
- [ ] `git init && git add . && git commit -m "Initial release"` completed
- [ ] `git remote add origin` points to correct GitHub URL
- [ ] `git push -u origin main` succeeded
- [ ] README renders on GitHub repo homepage with correct formatting and images

---

## Release v1.0.0

- [ ] Tag `v1.0.0` created (not just a branch)
- [ ] Release title: `PPM-EA v1.0.0 — Initial Public Release`
- [ ] Release description: pasted from `outreach/github_release_text_v1.md`
- [ ] `paper/paper_camera_ready.pdf` attached as release asset
- [ ] Release is published (not draft)

---

## Zenodo DOI

- [ ] Zenodo account connected to GitHub at https://zenodo.org/account/settings/github/
- [ ] `ppm-ea` repository toggled ON in Zenodo
- [ ] DOI received after v1.0.0 release (check email)
- [ ] DOI added to `CITATION.cff` → committed and pushed
- [ ] DOI added to BibTeX block in `README.md` → committed and pushed
- [ ] Zenodo record metadata verified (title, authors, description, license)

---

## Post-Release (Optional but Recommended)

- [ ] arXiv submission created (see `docs/publication_plan.md` Step 5)
- [ ] arXiv ID received → README badge added
- [ ] GitHub Sponsors application submitted
- [ ] Ko-fi account created and linked in README
- [ ] Post published on X (use `outreach/x_post_en.md` and `x_post_pt.md`)
- [ ] Repository added to relevant lists, forums, or paper pages (Papers with Code, etc.)

---

## Final Sanity Check Before Going Public

Run this sequence and confirm each output is as expected:

```bash
cd "C:\Users\Le\Desktop\jarvis_v2\ppm_ea"
python demo.py
python run_experiment.py
python post_run_report.py
python run_verifier_study.py
python verifier_comparison_report.py
python figures/generate_figures.py
python real_agent_pilot/run_real_pilot.py --dry-run
```

If all pass: the repository is ready for public release.

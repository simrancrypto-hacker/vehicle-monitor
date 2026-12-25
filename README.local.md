### Quick Push Checklist (PowerShell)
Once you place `README.md`, `config.py`, `merge_datasets.py`, and a `.gitignore` (so you don't accidentally push gigabytes of `raw_datasets/` or `.mp4` videos) into `vehicle-monitor/`:

```powershell
git add README.md config.py merge_datasets.py .gitignore
git commit -m "Add custom 5-class YOLOv8 vehicle detection pipeline and README"
git push origin main
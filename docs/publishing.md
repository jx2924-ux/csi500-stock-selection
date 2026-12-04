# Publishing to a personal GitHub repository

Suggested name: `csi500-stock-selection`

Suggested description: `CSI500 stock selection using a LightGBM–XGBoost rank ensemble, technical features, and constrained portfolio construction.`

The supplied checkout's `origin` is the course repository. Do not push personal work to that remote. Its history also tracks market data, so adding ignore rules alone does not remove those files from history.

Use the prepared `csi500-stock-selection-github.zip` as a clean source snapshot. It includes the source and documentation but excludes `.git`, data snapshots, caches, and generated portfolios. It preserves attribution without carrying over the course remote.

1. Extract the archive.
2. Create an empty repository under your own GitHub account. Choose visibility explicitly, taking the original course sharing rules into account.
3. In the extracted directory, run the commands below, replacing `YOUR_USERNAME` with your actual GitHub username.

```bash
git init -b main
git add .
git commit -m "Organize CSI500 stock-selection project"
git remote add origin https://github.com/YOUR_USERNAME/csi500-stock-selection.git
git push -u origin main
```

Alternatively, use GitHub's file upload interface to upload the extracted files, including `.gitignore`. Uploading just the ZIP will not render the project README as the repository landing page.

Add the final report, genuine experiment outputs, and verified competition results when available. Keep any new corrected experiments separate from the historical source snapshot.

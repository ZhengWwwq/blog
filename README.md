# RL & Reasoning Notes (Hugo + PaperMod)

A minimalist, Lil'Log-style academic blog powered by **Hugo + PaperMod** with native **KaTeX** LaTeX rendering and automatic **GitHub Pages** deployment.

## 1. Deploy to GitHub Pages as a Project Site (`/blog/`)

1. Create a public GitHub repository named `blog` (your existing `<YOUR_GITHUB_USERNAME>.github.io` homepage stays untouched).
2. Edit `hugo.yaml` and replace `<YOUR_GITHUB_USERNAME>`, `<YOUR_X_HANDLE>`, and `Your Name`.
3. Push this folder to GitHub:
   ```bash
   git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/blog.git
   git push -u origin main
   ```
4. In the `blog` repo, go to **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**.
5. Wait ~30 seconds, then visit `https://<YOUR_GITHUB_USERNAME>.github.io/blog/` (and add a link to `/blog/` from your personal homepage!).

> The GitHub Actions workflow automatically downloads the PaperMod theme if `themes/PaperMod` is not present, so you never have to fight git submodules.

## 2. Optional: Local Preview on macOS

```bash
brew install hugo
git clone --depth=1 https://github.com/adityatelange/hugo-PaperMod.git themes/PaperMod
hugo server -D
```

Then open `http://localhost:1313/`.

## 3. Writing a New Post

Create a new folder under `content/posts/my-post-slug/index.md` with front matter:

```yaml
---
title: "My New Post"
date: 2026-12-05
tags: ["RL", "LLM"]
math: true
---
```

Inline math (`$...$`) and display math (`$$...$$`) are passed directly to KaTeX via Hugo's Goldmark passthrough extension.

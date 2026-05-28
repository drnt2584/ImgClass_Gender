# Push This Repo to github.com/drnt2584

Step-by-step for getting `ImgClass_Gender` onto your GitHub account.

---

## 0. One-time setup (skip if already done)

**Install / verify Git:**

```bash
git --version
```

If it asks to install command line tools, accept.

**Tell Git who you are** (only need to do this once per machine):

```bash
git config --global user.name  "Dr Nick"
git config --global user.email "ai@halalify.fyi"
```

**Authenticate with GitHub.** Easiest path is the GitHub CLI:

```bash
brew install gh
gh auth login
```

Choose: GitHub.com → HTTPS → Login with a web browser. It opens your browser, you confirm, done. (Alternative: create a Personal Access Token at https://github.com/settings/tokens and paste it when `git push` prompts for a password.)

---

## 1. Create the empty repo on GitHub

Two options — pick one.

**Option A (one command, if you installed `gh`):**

```bash
cd "/Users/drnt/AI/ImgClass_Gender"
gh repo create drnt2584/ImgClass_Gender --public --source=. --remote=origin --description "Cross-platform gender image classifier — SwiftUI/Core ML + PyTorch/ONNX"
```

That creates the repo on GitHub *and* wires up the `origin` remote. Skip to step 3.

**Option B (manual via the website):**

1. Go to https://github.com/new
2. Owner: `drnt2584`
3. Repository name: `ImgClass_Gender`
4. Public (so MDEC can view it without a login)
5. Do **not** tick "Add a README", "Add .gitignore", or "Add a license" — you already have them.
6. Click **Create repository**.

---

## 2. Initialise the local repo

```bash
cd "/Users/drnt/AI/ImgClass_Gender"
git init -b main
git add .
git commit -m "Initial commit: cross-platform gender classifier (SwiftUI + PyTorch/ONNX)"
```

If you used Option B above, also add the remote now:

```bash
git remote add origin https://github.com/drnt2584/ImgClass_Gender.git
```

Verify:

```bash
git remote -v
# should show:
# origin  https://github.com/drnt2584/ImgClass_Gender.git (fetch)
# origin  https://github.com/drnt2584/ImgClass_Gender.git (push)
```

---

## 3. Push

```bash
git push -u origin main
```

The `-u` sets `main` as the default upstream, so next time you can just run `git push`.

If it asks for a username / password, username is `drnt2584` and the "password" is your Personal Access Token (not your GitHub login password — GitHub disabled that years ago).

Your repo is now live at:

**https://github.com/drnt2584/ImgClass_Gender**

---

## 4. Polish the repo page (5 minutes, optional but worth it)

Open the repo on GitHub and:

1. Click the ⚙️ gear next to **About** (right sidebar):
   - **Description:** `Cross-platform gender image classifier — SwiftUI/Core ML + PyTorch/ONNX`
   - **Website:** leave blank
   - **Topics:** `machine-learning`, `coreml`, `swiftui`, `pytorch`, `onnx`, `image-classification`, `mobilenetv3`, `apple-silicon`
2. Confirm the README renders with the banner + architecture diagram + app mockup.
3. Pin the repo to your profile: profile page → **Customize your pins** → tick `ImgClass_Gender`.

---

## 5. The link to send the MDEC officer

> **GitHub:** https://github.com/drnt2584/ImgClass_Gender  
> **Case study:** https://github.com/drnt2584/ImgClass_Gender/blob/main/PORTFOLIO.md

Done.

---

## Future updates

Whenever you change files:

```bash
cd "/Users/drnt/AI/ImgClass_Gender"
git add .
git commit -m "Describe what you changed"
git push
```

---

## Common snags

| Problem | Fix |
|---|---|
| `Permission denied (publickey)` | You picked SSH but haven't added an SSH key. Easier: use the HTTPS URL above and `gh auth login`. |
| Push rejected, "remote contains work..." | The GitHub repo isn't actually empty. Run `git pull origin main --rebase` then `git push`. |
| `genderclass4.onnx.data` push hangs | It's 16 MB — fine for GitHub (limit is 100 MB per file). Just give it a minute on a slow connection. |
| Want to hide the model weights | Edit `.gitignore`, uncomment the `*.pt` / `*.onnx*` lines, then `git rm --cached <file>` and commit. |

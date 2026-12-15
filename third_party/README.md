# Optional third-party code

This repository does **not** contain EasyMaple or its model weights.

The lie-detector auto-solver can use the motion solver from
<https://github.com/wanliAlex/easymaple> if the user obtains it separately.
At the time of writing that repository had **no root LICENSE**, so it is not
redistributed here and its use/redistribution is the user's responsibility.

For local evaluation, the tested instructions were:

```powershell
git clone --depth 1 --filter=blob:none --sparse --branch mainline https://github.com/wanliAlex/easymaple.git third_party\easymaple
git -C third_party\easymaple sparse-checkout set src/easymaple/detection assets
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-lie.txt
```

The version tested in the author's build was commit
`14417172595ac955d00a6159b76b4727e4fe7267`.

`third_party/easymaple/` is excluded by `.gitignore` and by the release builder.
Do not add it to the repository unless you have established the necessary
licence permissions.

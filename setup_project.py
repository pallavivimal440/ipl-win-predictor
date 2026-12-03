import os

folders = ["data", "notebooks", "src", "models"]
for f in folders:
    os.makedirs(f, exist_ok=True)

with open("requirements.txt", "w") as f:
    f.write("pandas\nnumpy\nmatplotlib\nseaborn\nscikit-learn\nstreamlit\njoblib\njupyter\n")

with open(".gitignore", "w") as f:
    f.write("__pycache__/\n.ipynb_checkpoints/\n*.pyc\ndata/*.csv\n.venv/\n")

print("Folders and files have been created!")
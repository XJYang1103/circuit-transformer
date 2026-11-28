"""Read flat or sharded JSON datasets without following directory links."""
import os

def dataset_files(path):
    files = []
    for root, dirs, names in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith('.') and not os.path.islink(os.path.join(root, d))]
        files.extend(os.path.relpath(os.path.join(root, n), path) for n in names if n.endswith('.json') and os.path.isfile(os.path.join(root, n)))
    return sorted(files, key=lambda p: (os.path.basename(p), p))

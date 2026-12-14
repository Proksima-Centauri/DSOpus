
#!/usr/bin/env python3

import os
import sys
from pathlib import Path

EXTENSIONS = {
    ".py", ".cpp", ".c", ".h", ".hpp",
    ".rs", ".js", ".jsx", ".ts", ".tsx",
    ".html", ".css", ".scss", ".java",
    ".go", ".swift", ".kt", ".sh",
    ".qml", ".xml", ".json", ".toml",
    ".md"
}

IGNORE_DIRS = {
    ".git", "__pycache__", "node_modules",
    ".venv", "venv", "build", "dist",
    "target", ".idea", ".vscode"
}


def count_file(path):
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()
    except Exception:
        return None

    total = len(lines)
    blank = 0
    comment = 0

    for line in lines:
        stripped = line.strip()

        if not stripped:
            blank += 1
        elif stripped.startswith(("#", "//", "/*", "*", "<!--")):
            comment += 1

    code = total - blank - comment

    return total, code, blank, comment


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

    if not folder.is_dir():
        print(f"Folder nie istnieje: {folder}")
        return

    totals = [0, 0, 0, 0]
    files = 0

    for root, dirs, filenames in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for filename in filenames:
            path = Path(root) / filename

            if path.suffix.lower() not in EXTENSIONS:
                continue

            result = count_file(path)

            if result is None:
                continue

            files += 1

            for i, value in enumerate(result):
                totals[i] += value

    total, code, blank, comment = totals

    print("\n========== LOC REPORT ==========")
    print(f"Folder:          {folder.resolve()}")
    print(f"Files:           {files}")
    print("--------------------------------")
    print(f"Total lines:     {total:,}")
    print(f"Code lines:      {code:,}")
    print(f"Blank lines:     {blank:,}")
    print(f"Comment lines:   {comment:,}")
    print("================================")


if __name__ == "__main__":
    main()


"""Resolve Kaggle dataset mount aliases without network access."""

from pathlib import Path


def resolve_path(path, must_be_dir=False):
    path = Path(path)
    if path.exists() and path.is_dir() == must_be_dir:
        return path.resolve()
    parts = path.parts
    if "/kaggle/input" in str(path):
        # fallback: cùng các thành phần đuôi, chỉ khác mount prefix
        for n in (4, 3, 2):
            suffix = Path(*parts[-n:])
            for candidate in Path("/kaggle/input").glob("**/" + str(suffix)):
                if candidate.exists() and candidate.is_dir() == must_be_dir:
                    print("Fallback path:", path, "->", candidate)
                    return candidate.resolve()
    raise FileNotFoundError(
        f"Không tìm thấy {path}. Hãy Attach datasets và kiểm tra mount path Kaggle."
    )

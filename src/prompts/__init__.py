from pathlib import Path

_PROMPTS_ROOT = Path(__file__).resolve().parent


def load_prompt(relative_path: str) -> str:
    """Đọc nội dung 1 file .md trong src/prompts/ (vd "generation/system.md").
    Chỉ gọi ở module-level lúc import — kết quả gán thẳng vào hằng số, nên tự
    nhiên chỉ đọc file 1 lần cho suốt vòng đời process, không cần cache riêng.
    """
    return (_PROMPTS_ROOT / relative_path).read_text(encoding="utf-8").strip()


def load_prompt_dir(relative_dir: str) -> dict[str, str]:
    """Đọc toàn bộ file .md trong 1 thư mục con thành dict {tên_file: nội
    dung} — dùng cho các bộ bản dịch tĩnh theo mã ngôn ngữ (vd
    messages/security_answer_translations/vi.md -> key "vi").
    """
    directory = _PROMPTS_ROOT / relative_dir
    return {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in sorted(directory.glob("*.md"))
    }

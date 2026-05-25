#!/usr/bin/env python3
import subprocess
import shutil
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fast-grep")

IGNORED_GLOBS = [
    "node_modules",
    ".git",
    ".svn",
    ".hg",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".env",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
    "vendor",
    "Pods",
    ".gradle",
    ".idea",
    ".vscode",
    ".DS_Store",
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.bundle.js",
    "*.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Gemfile.lock",
    "Cargo.lock",
]

DEFAULT_MAX_RESULTS = 200
DEFAULT_CONTEXT_LINES = 2


def _build_rg_command(
    keyword: str,
    search_path: str,
    file_type: str | None,
    max_results: int,
    context_lines: int,
    case_sensitive: bool,
    regex: bool,
    whole_words: bool,
) -> list[str]:
    cmd = [
        shutil.which("rg") or "rg",
        "--line-number",
        "--column",
        "--color=never",
        "--no-heading",
        "--with-filename",
        f"--max-count={max_results}",
        f"--context={context_lines}",
    ]

    for g in IGNORED_GLOBS:
        cmd.extend(["--glob", f"!{g}"])

    if file_type:
        cmd.extend(["--type", file_type])

    if not case_sensitive:
        cmd.append("--ignore-case")

    if regex:
        cmd.append("--regexp")
    else:
        cmd.append("--fixed-strings")

    if whole_words:
        cmd.append("--word-regexp")

    cmd.extend(["--", keyword, search_path])
    return cmd


@mcp.tool()
def fast_code_search(
    keyword: str,
    search_path: str = ".",
    file_type: str | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
    context_lines: int = DEFAULT_CONTEXT_LINES,
    case_sensitive: bool = False,
    regex: bool = False,
    whole_words: bool = False,
) -> str:
    """极速本地代码搜索工具：使用 ripgrep (rg) 系统命令进行代码检索，自动忽略 node_modules、.git 等无关目录。

    参数:
        keyword: 要搜索的关键字（默认按字面量搜索，regex=True 时按正则搜索）
        search_path: 搜索路径，默认当前目录 "."
        file_type: 限定文件类型，如 "py", "ts", "js", "rust" 等（传递给 rg --type）
        max_results: 最大返回结果数，默认 200
        context_lines: 匹配行上下文行数，默认 2
        case_sensitive: 是否区分大小写，默认 False
        regex: 是否将 keyword 视为正则表达式，默认 False
        whole_words: 是否按完整单词匹配，默认 False
    """
    cmd = _build_rg_command(
        keyword=keyword,
        search_path=search_path,
        file_type=file_type,
        max_results=max_results,
        context_lines=context_lines,
        case_sensitive=case_sensitive,
        regex=regex,
        whole_words=whole_words,
    )

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "搜索超时（30秒），请缩小搜索范围或增加过滤条件。"
    except FileNotFoundError:
        return "未找到 ripgrep (rg)，请先安装：https://github.com/BurntSushi/ripgrep"

    output = result.stdout.strip()
    if not output:
        if result.returncode == 1:
            return f"未找到匹配项：{keyword}"
        if result.returncode == 2:
            return f"搜索出错：{result.stderr.strip()}"
        return f"未找到匹配项：{keyword}"

    truncated = ""
    lines = output.split("\n")
    line_count = len(lines)
    if line_count > max_results:
        truncated = f"\n\n... 共 {line_count} 行输出，已截断至前 {max_results} 行 ...\n"
        output = "\n".join(lines[:max_results])

    return f"{output}{truncated}"


if __name__ == "__main__":
    mcp.run()
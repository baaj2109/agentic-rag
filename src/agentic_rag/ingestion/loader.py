from __future__ import annotations

from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from agentic_rag.models.schemas import Document
from agentic_rag.utils import retry

# 二進位檔案副檔名集合：載入目錄時跳過這些副檔名的檔案
_BINARY_EXTS = frozenset(
    {
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".mp3",
        ".mp4",
        ".avi",
        ".mov",
        ".wav",
        ".flac",
        ".bin",
        ".exe",
        ".o",
        ".obj",
        ".class",
        ".wasm",
    }
)


class DocumentLoader:
    """Load documents from text files, Markdown, PDFs, web pages, or entire directories."""

    @staticmethod
    async def load_text(path: str | Path) -> list[Document]:
        """Load a plain-text file as a single document.

        Args:
            path: Path to the text file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        content = path.read_text(encoding="utf-8")  # 以 UTF-8 編碼讀取純文字內容
        return [Document(content=content, source=str(path), metadata={"type": "text"})]  # 封裝為單一文件回傳

    @staticmethod
    async def load_markdown(path: str | Path) -> list[Document]:
        """Load a Markdown file as a single document.

        Args:
            path: Path to the markdown file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        content = path.read_text(encoding="utf-8")  # 以 UTF-8 編碼讀取 Markdown 內容
        return [Document(content=content, source=str(path), metadata={"type": "markdown"})]  # 封裝為單一文件回傳

    @staticmethod
    async def load_pdf(path: str | Path) -> list[Document]:
        """Load a PDF file, extracting each page as a separate document.

        Args:
            path: Path to the PDF file.

        Returns:
            list[Document]: One Document per non-empty page.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        reader = PdfReader(str(path))  # 建立 PDF 讀取器
        pages = []  # 儲存各頁提取結果
        # 逐頁提取文字，跳過空白頁
        for i, page in enumerate(reader.pages):
            text = page.extract_text()  # 提取該頁文字
            if text.strip():
                # 啟發式品質檢查：檢查可列印字元比例
                printable = sum(1 for c in text if c.isprintable() or c.isspace())  # 可列印字元數
                quality_ratio = printable / len(text) if text else 0  # 計算品質比例

                pages.append(
                    Document(
                        content=text,
                        source=f"{path}#page={i + 1}",
                        metadata={
                            "type": "pdf",
                            "page": i + 1,
                            "file": str(path),
                            "extraction_quality": round(quality_ratio, 2),
                            "low_quality_warning": quality_ratio < 0.8,
                        },
                    )
                )
        return pages

    @staticmethod
    async def load_excel(path: str | Path) -> list[Document]:
        """Load an Excel file as a single document.

        Args:
            path: Path to the Excel file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        from markitdown import MarkItDown  # type:ignore  # 延遲匯入以避免依賴問題

        md = MarkItDown(enable_plugins=False)  # 建立 Markdown 轉換器（停用外掛）
        result = md.convert(str(path))  # 將 Excel 轉為文字內容
        return [
            Document(content=result.text_content, source=str(path), metadata={"type": "excel"})
        ]  # 封裝為單一文件回傳

    @staticmethod
    async def load_docx(path: str | Path) -> list[Document]:
        """Load a Docx file as a single document.

        Args:
            path: Path to the Docx file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        from markitdown import MarkItDown  # type:ignore  # 延遲匯入以避免依賴問題

        md = MarkItDown(enable_plugins=False)  # 建立 Markdown 轉換器（停用外掛）
        result = md.convert(str(path))  # 將 Docx 轉為文字內容
        return [
            Document(content=result.text_content, source=str(path), metadata={"type": "docx"})
        ]  # 封裝為單一文件回傳

    @staticmethod
    @retry(attempts=3, delay=2.0)
    async def load_web(url: str) -> list[Document]:
        """Fetch a web page and extract its readable text content.

        Strips script, style, nav, footer, and header elements.

        Args:
            url: The URL to fetch.

        Returns:
            list[Document]: A single Document with the extracted text.
        """
        async with httpx.AsyncClient(timeout=30) as client:  # 建立非同步 HTTP 客戶端（逾時 30 秒）
            resp = await client.get(url)  # 發送 GET 請求取得網頁
            resp.raise_for_status()  # 若 HTTP 狀態非 2xx 則拋出例外
            soup = BeautifulSoup(resp.text, "html.parser")  # 解析 HTML 文件
            # 移除網頁中不相關的元素
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()  # 移除該元素及其內容
            text = soup.get_text(separator="\n", strip=True)  # 提取可見文字
            return [Document(content=text, source=url, metadata={"type": "web", "url": url})]  # 封裝為單一文件回傳

    @staticmethod
    async def load_directory(path: str | Path, max_depth: int = 10) -> list[Document]:
        """Recursively load all non-binary files from a directory.

        Skips hidden files (names starting with ``.``) and binary extensions.
        Enforces a maximum recursion depth.

        Args:
            path: Root directory to walk.
            max_depth: Maximum directory depth to traverse (default 10).

        Returns:
            list[Document]: All loadable documents found.
        """
        path = Path(path)  # 將輸入路徑轉為 Path 物件
        docs: list[Document] = []  # 累積所有載入的文件
        # 遞迴遍歷目錄中所有檔案
        for file in path.rglob("*"):
            # 檢查深度
            try:
                depth = len(file.relative_to(path).parts)  # 計算相對深度
            except ValueError:
                depth = 0

            if depth > max_depth:  # 超過最大深度則跳過
                continue

            if file.is_file() and not any(p.startswith(".") for p in file.relative_to(path).parts):  # 僅處理非隱藏檔案
                ext = file.suffix.lower()  # 取得小寫副檔名
                # 跳過二進位檔案（圖片、壓縮檔等）
                if ext in _BINARY_EXTS:
                    continue
                try:
                    if ext in (".md", ".mdx"):
                        docs.extend(await DocumentLoader.load_markdown(file))  # 載入 Markdown
                    elif ext == ".pdf":
                        docs.extend(await DocumentLoader.load_pdf(file))  # 載入 PDF
                    elif ext == ".docx":
                        docs.extend(await DocumentLoader.load_docx(file))  # 載入 Docx
                    elif ext == ".xlsx":
                        docs.extend(await DocumentLoader.load_excel(file))  # 載入 Excel
                    else:
                        docs.extend(await DocumentLoader.load_text(file))  # 預設以純文字載入
                except Exception as e:
                    print(f"Skip {file}: {e}")  # 載入失敗則跳過並印出訊息
        return docs

    @staticmethod
    async def load(path_or_url: str) -> list[Document]:
        """Auto-detect source type and load it.

        Supports URLs, directories, PDFs, Markdown, and plain text files.

        Args:
            path_or_url: File path, directory path, or URL.

        Returns:
            list[Document]: The loaded documents.
        """
        # 根據路徑前綴或副檔名自動選擇載入方式
        if path_or_url.startswith(("http://", "https://")):
            return await DocumentLoader.load_web(path_or_url)  # URL 視為網頁
        p = Path(path_or_url)
        if p.is_dir():
            return await DocumentLoader.load_directory(p)  # 目錄遞迴載入
        ext = p.suffix.lower()  # 取得小寫副檔名
        if ext == ".pdf":
            return await DocumentLoader.load_pdf(p)  # PDF 檔案
        if ext in (".md", ".mdx"):
            return await DocumentLoader.load_markdown(p)  # Markdown 檔案
        if ext == ".docx":
            return await DocumentLoader.load_docx(p)  # Word 檔案
        if ext == ".xlsx":
            return await DocumentLoader.load_excel(p)  # Excel 檔案
        # 預設當作純文字處理
        return await DocumentLoader.load_text(p)  # 其餘視為純文字

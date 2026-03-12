from pathlib import Path
from app.utils.logger import create_logger
import os
from app.utils.docling_doc_to_block import convert_raw_pdf_to_blocks


def main():
    root = Path.cwd()

    type_dirs = ["jds", "resumes"]

    for type_dir in type_dirs:
        dir_path = root / "data" / type_dir / "raw"
        for file_name in os.listdir(dir_path):
            pdf_path = dir_path / file_name

            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF not found at: {pdf_path}")

            # check if processed file already exists
            processed_json_path = (
                root
                / "data"
                / type_dir
                / "processed"
                / f"{Path(file_name).stem}_processed.json"
            )
            print(processed_json_path)
            if processed_json_path.exists():
                print(f"Proccessed file {file_name} exists, Skip to next file.")
                break

            # Convert pdf file to bytes
            pdf_bytes = pdf_path.read_bytes()
            print(f"Loaded PDF successfully. Size: {len(pdf_bytes)} bytes")

            # Create Blocks
            if type_dir == "jds":
                convert_raw_pdf_to_blocks(
                    doc_name=file_name, doc_bytes=pdf_bytes, is_jd=True
                )
            else:
                convert_raw_pdf_to_blocks(
                    doc_name=file_name, doc_bytes=pdf_bytes, is_jd=False
                )


if __name__ == "__main__":
    main()

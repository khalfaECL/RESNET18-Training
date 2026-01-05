import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

DATA_URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "hymenoptera_data.zip"

    if not zip_path.exists():
        print(f"Downloading to {zip_path}...")
        urlretrieve(DATA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    print(f"Extracted to {output_dir / 'hymenoptera_data'}")


if __name__ == "__main__":
    main()

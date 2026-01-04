#!/usr/bin/env python
"""Download mouse hypothalamus scRNA-seq datasets from GEO.

Downloads:
- Campbell (GSE93374): Arcuate hypothalamus + Median eminence
- Chen (GSE87544): Hypothalamus (whole)

Usage:
    python benchmarks/3_real_data/download_data.py
    python benchmarks/3_real_data/download_data.py --dataset campbell
    python benchmarks/3_real_data/download_data.py --dataset chen
"""
import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

from config import RealDataConfig


def download_file(url: str, dest_path: Path, verbose: bool = True) -> bool:
    """Download a file from URL to destination path.

    Parameters
    ----------
    url : str
        URL to download from
    dest_path : Path
        Destination file path
    verbose : bool
        Print progress

    Returns
    -------
    success : bool
        True if download succeeded
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        if verbose:
            print(f"  File already exists: {dest_path}")
        return True

    if verbose:
        print(f"  Downloading: {url}")
        print(f"  To: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path)
        if verbose:
            print(f"  Download complete: {dest_path.stat().st_size / 1e6:.1f} MB")
        return True
    except Exception as e:
        print(f"  Error downloading {url}: {e}")
        return False


def download_campbell(config: RealDataConfig, verbose: bool = True) -> bool:
    """Download Campbell dataset (GSE93374).

    Parameters
    ----------
    config : RealDataConfig
        Configuration object
    verbose : bool
        Print progress

    Returns
    -------
    success : bool
        True if download succeeded
    """
    print("\n" + "=" * 60)
    print("Downloading Campbell dataset (GSE93374)")
    print("Arcuate hypothalamus + Median eminence")
    print("=" * 60)

    dataset_info = config.datasets["campbell"]
    raw_dir = config.data_dir / "campbell" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Download DGE matrix
    url = dataset_info["ftp_url"]
    dest_file = raw_dir / "GSE93374_Merged_all_020816_DGE.txt.gz"

    success = download_file(url, dest_file, verbose)

    if success and verbose:
        print(f"\nCampbell data downloaded to: {raw_dir}")

    return success


def download_chen(config: RealDataConfig, verbose: bool = True) -> bool:
    """Download Chen dataset (GSE87544).

    Parameters
    ----------
    config : RealDataConfig
        Configuration object
    verbose : bool
        Print progress

    Returns
    -------
    success : bool
        True if download succeeded
    """
    print("\n" + "=" * 60)
    print("Downloading Chen dataset (GSE87544)")
    print("Hypothalamus (whole) - includes normal vs food-deprived")
    print("=" * 60)

    raw_dir = config.data_dir / "chen" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Chen dataset has multiple files
    # Main count matrix and cluster identity
    files_to_download = [
        "GSE87544_Merged_17samples_14437cells_count.txt.gz",  # Raw counts
        "GSE87544_1443737Cells.SVM.cluster.identity.renamed.csv.gz",  # Cell type annotations
    ]

    base_url = "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87544/suppl/"

    all_success = True
    for filename in files_to_download:
        url = base_url + filename
        dest_file = raw_dir / filename
        success = download_file(url, dest_file, verbose)
        all_success = all_success and success

    if all_success and verbose:
        print(f"\nChen data downloaded to: {raw_dir}")

    return all_success


def download_all(config: RealDataConfig, verbose: bool = True) -> bool:
    """Download all datasets.

    Parameters
    ----------
    config : RealDataConfig
        Configuration object
    verbose : bool
        Print progress

    Returns
    -------
    success : bool
        True if all downloads succeeded
    """
    campbell_success = download_campbell(config, verbose)
    chen_success = download_chen(config, verbose)

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"Campbell (GSE93374): {'OK' if campbell_success else 'FAILED'}")
    print(f"Chen (GSE87544): {'OK' if chen_success else 'FAILED'}")

    return campbell_success and chen_success


def main():
    parser = argparse.ArgumentParser(
        description="Download mouse hypothalamus scRNA-seq datasets from GEO"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["campbell", "chen", "all"],
        default="all",
        help="Which dataset to download (default: all)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()
    config = RealDataConfig()
    verbose = not args.quiet

    if args.dataset == "campbell":
        success = download_campbell(config, verbose)
    elif args.dataset == "chen":
        success = download_chen(config, verbose)
    else:
        success = download_all(config, verbose)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())

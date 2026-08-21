import shutil
import time
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import hf_hub_download

REPO_ID = "totalorganfailure/lobster-data"
REPO_TYPE = "dataset"
TRADING_DATE = "2012-06-21"
LEVELS = 10
TICKERS: List[str] = ["AAPL", "MSFT", "GOOG", "INTC", "AMZN"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA_DIR = PROJECT_ROOT / "data" / "lobster"

SLEEP_BETWEEN_FILES_SECONDS = 2.0


def build_file_list(ticker: str) -> List[Tuple[str, str]]:
    folder = f"LOBSTER_SampleFile_{ticker}_{TRADING_DATE}_{LEVELS}"
    suffix = f"{ticker}_{TRADING_DATE}_34200000_57600000"
    filenames = [
        f"{suffix}_message_{LEVELS}.csv",
        f"{suffix}_orderbook_{LEVELS}.csv",
    ]
    return [(f"{folder}/{name}", name) for name in filenames]


def download_file(repo_path: str, local_filename: str, ticker: str) -> bool:
    file_type = "message" if "_message_" in local_filename else "orderbook"
    dest_path = LOCAL_DATA_DIR / local_filename

    if dest_path.exists():
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"[{ticker}] {file_type:9s} cached      {size_mb:8.2f} MB  {dest_path.name}")
        return True

    start = time.monotonic()
    try:
        cached_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=repo_path,
        )
    except Exception as exc:
        elapsed = time.monotonic() - start
        print(f"[{ticker}] {file_type:9s} FAILED      after {elapsed:6.2f}s  error: {exc}")
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached_path, dest_path)

    elapsed = time.monotonic() - start
    size_mb = dest_path.stat().st_size / (1024 * 1024)
    print(f"[{ticker}] {file_type:9s} downloaded  {size_mb:8.2f} MB  {elapsed:6.2f}s")
    return True


def download_ticker(ticker: str) -> bool:
    success = True
    for repo_path, local_filename in build_file_list(ticker):
        try:
            ok = download_file(repo_path, local_filename, ticker)
        except Exception as exc:
            print(f"[{ticker}] unexpected error on {local_filename}: {exc}")
            ok = False
        success = success and ok
        time.sleep(SLEEP_BETWEEN_FILES_SECONDS)
    return success


def main() -> None:
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading LOBSTER data into: {LOCAL_DATA_DIR}\n")

    results = {}
    for ticker in TICKERS:
        print(f"--- {ticker} ---")
        results[ticker] = download_ticker(ticker)
        print()

    print("=== Summary ===")
    failed = [t for t, ok in results.items() if not ok]
    for ticker, ok in results.items():
        print(f"{ticker}: {'OK' if ok else 'FAILED'}")

    if failed:
        print(f"\n{len(failed)} ticker(s) had failures: {', '.join(failed)}")
        raise SystemExit(1)

    print("\nAll tickers downloaded successfully.")


if __name__ == "__main__":
    main()

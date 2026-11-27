"""Open this file in Spyder and press F5 to run the UPV example."""

from pathlib import Path

from upv.upv_example import main


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().with_name("results")
    main(["--output-dir", str(output_dir), "--show"])

# Benchmark input

Run `python -m scripts.download_data` from the project root. The official challenge archive is tried first. Only its named train.txt member is read and its SHA-256 is checked. A mirror is accepted only if its training bytes match exactly. For manual placement, save the unmodified training member as `data/raw/train.txt` and run the same command to verify it. A previously downloaded official ZIP can be supplied with `--archive PATH`.

The training file contains complete simulated trajectories. The original test.txt and final_test.txt end early and have no public RUL labels. Public source distribution excludes the raw observations. A real single-observation template is generated locally at training time.

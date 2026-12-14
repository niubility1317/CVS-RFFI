"""The matrix changes both optimization seeds, keeping the data realization fixed."""
RUN = "20261215-phase1-iq-replication-wisig-lora-m16-r11"
SEEDS = {"D1": (2026121512, 2026121552), "D2": (2026121513, 2026121553)}
FAMILY = {prefix + str(i): arm for prefix in SEEDS
          for i, arm in enumerate(("S3", "C1", "C2", "C3"))}
ARMS = tuple(FAMILY)


def base_row(row):
    if row not in FAMILY:
        raise ValueError(row)
    return row[:2] + "0"

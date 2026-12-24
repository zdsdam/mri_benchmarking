"""Public experiment names. Private pilot IDs must never be parsed as benchmark IDs."""
from pathlib import Path

# Explicit allowlist. Legacy e2 was an occupancy pilot and is deliberately absent.
NETWORKS = {'E1':'e1', 'E2':'e3', 'E3':'e4', 'E4':'loss_only'}
# Use reader-facing names in command-line help.
LABELS = {'E1':'Intensity only', 'E2':'Distance input', 'E3':'Input and directional loss',
          'E4':'Training-only loss'}
SEEDS = (42,43,44)
MODES = ('thick','skip')
# Read bundled inputs from the package and write run outputs relative to the working directory.
BASE = Path(__file__).parent
ROOT = Path('outputs/reproduction')
